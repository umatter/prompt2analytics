//! Markdown rendering utilities
//!
//! Converts markdown text to Dioxus RSX elements using pulldown-cmark

use dioxus::prelude::*;
use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};

/// Neutralize unsafe URL schemes in markdown link destinations.
///
/// Markdown destinations are attacker-influenceable (LLM output, user text,
/// tool results). Rendering `[x](javascript:…)` / `data:` URLs as an `href`
/// allows script execution in the page origin on click — which on the web
/// build can read the bring-your-own-key API key from `localStorage`.
///
/// Only an allowlist of schemes is permitted; everything else collapses to
/// `"#"`. Relative URLs (no scheme) and fragments/queries are allowed. Control
/// characters are stripped first because browsers ignore them when resolving a
/// URL, so `java&#9;script:` style obfuscation can't slip a scheme past us.
///
/// Images do not use this directly: [`classify_image`] decides whether an
/// image is inlined at all, and only the link fallback goes through here.
fn sanitize_url(url: &str) -> String {
    let cleaned = strip_control_and_trim(url);
    let trimmed = cleaned.as_str();

    if let Some(colon) = trimmed.find(':') {
        let scheme = &trimmed[..colon];
        let looks_like_scheme = !scheme.is_empty()
            && scheme
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_alphabetic())
            && scheme
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'+' | b'-' | b'.'));
        if looks_like_scheme
            && !matches!(
                scheme.to_ascii_lowercase().as_str(),
                "http" | "https" | "mailto" | "tel"
            )
        {
            return "#".to_string();
        }
    }

    trimmed.to_string()
}

/// Remove control characters (which browsers ignore when resolving a URL) and
/// surrounding whitespace.
fn strip_control_and_trim(url: &str) -> String {
    let cleaned: String = url.chars().filter(|c| !c.is_control()).collect();
    cleaned.trim().to_string()
}

/// How a markdown image is rendered.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ImageRender {
    /// Rendered as an `<img>`: an inline base64 raster `data:` URI, which the
    /// browser decodes locally without any network request.
    Inline { src: String },
    /// Rendered as a link the user can choose to open; nothing is fetched
    /// automatically. `href` has been through [`sanitize_url`].
    Link { href: String },
}

/// `data:` prefixes (compared ASCII-case-insensitively) that may be inlined.
/// SVG is excluded because it is script-capable.
const INLINE_IMAGE_PREFIXES: [&str; 4] = [
    "data:image/png;base64,",
    "data:image/jpeg;base64,",
    "data:image/gif;base64,",
    "data:image/webp;base64,",
];

/// Decide how a markdown image destination is rendered.
///
/// Assistant markdown is attacker-influenceable (prompt injection through a
/// loaded dataset), so an `<img>` pointing at a remote URL would make the
/// browser send data to a model-chosen host as soon as the reply renders.
/// Only base64 PNG/JPEG/GIF/WebP `data:` images are inlined; every other
/// image, remote or relative, becomes a link.
fn classify_image(dest_url: &str) -> ImageRender {
    let cleaned = strip_control_and_trim(dest_url);
    let lower = cleaned.to_ascii_lowercase();
    if INLINE_IMAGE_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
    {
        ImageRender::Inline { src: cleaned }
    } else {
        ImageRender::Link {
            href: sanitize_url(dest_url),
        }
    }
}

/// The pulldown-cmark extensions [`render_markdown`] parses: exactly the ones it draws.
///
/// `Options::all()` would also enable smart punctuation, which rewrites `--robust` as an en dash and
/// straight quotes as curly ones, breaking commands copied from an answer. It would also enable
/// footnotes, task lists, metadata blocks, heading attributes, definition lists and GFM blockquote
/// tags, whose events the renderer skips, so their markers would vanish. Without them that text
/// stays literal CommonMark.
fn markdown_options() -> Options {
    Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_MATH
}

thread_local! {
    /// The exhibit viewer while [`render_answer`] runs: tables then get
    /// their expand and export actions.
    static EXHIBITS: std::cell::Cell<Option<crate::exhibit::ExhibitViewer>> =
        const { std::cell::Cell::new(None) };
}

/// [`render_markdown`] for an answer in the transcript: each table gets the
/// exhibit actions (expand, csv, latex, copy) under it.
pub fn render_answer(text: &str, viewer: Option<crate::exhibit::ExhibitViewer>) -> Element {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            EXHIBITS.with(|e| e.set(None));
        }
    }
    EXHIBITS.with(|e| e.set(viewer));
    let _reset = Reset;
    render_markdown(text)
}

/// Render markdown text to RSX elements with proper styling
pub fn render_markdown(text: &str) -> Element {
    let text = escape_amount_dollars(text);
    let parser = Parser::new_ext(&text, markdown_options());
    let events: Vec<Event> = parser.collect();

    let elements = render_events(&events);

    rsx! {
        div { class: "prose prose-sm max-w-none dark:prose-invert",
            {elements.into_iter()}
        }
    }
}

/// `text` with each dollar sign escaped that opens inline math only because pulldown-cmark
/// paired it with an amount's dollar. Pandoc's rule tells math from money: a closing `$` is never
/// followed by a digit, so in "**$894** and **$1,345**" neither dollar is math. Each pair that
/// breaks the rule has its opening `$` escaped, and the text is parsed again until none does;
/// every pass escapes at least one dollar, so the loop ends.
fn escape_amount_dollars(text: &str) -> std::borrow::Cow<'_, str> {
    let mut text = std::borrow::Cow::Borrowed(text);
    loop {
        let openers: Vec<usize> = Parser::new_ext(&text, markdown_options())
            .into_offset_iter()
            .filter_map(|(event, range)| match event {
                Event::InlineMath(_)
                    if text[range.end..].starts_with(|c: char| c.is_ascii_digit()) =>
                {
                    Some(range.start)
                }
                _ => None,
            })
            .collect();
        if openers.is_empty() {
            return text;
        }
        let mut escaped = String::with_capacity(text.len() + openers.len());
        let mut last = 0;
        for at in openers {
            escaped.push_str(&text[last..at]);
            escaped.push('\\');
            last = at;
        }
        escaped.push_str(&text[last..]);
        text = std::borrow::Cow::Owned(escaped);
    }
}

/// Recursively render markdown events into elements
fn render_events(events: &[Event]) -> Vec<Element> {
    let mut elements: Vec<Element> = Vec::new();
    let mut idx = 0;

    while idx < events.len() {
        match &events[idx] {
            Event::Start(tag) => {
                let (element, consumed) = render_tag(tag, &events[idx..]);
                elements.push(element);
                idx += consumed;
            }
            Event::Text(text) => {
                let t = text.to_string();
                elements.push(rsx! { "{t}" });
                idx += 1;
            }
            Event::Code(code) => {
                let c = code.to_string();
                elements.push(rsx! {
                    code { class: "px-1.5 py-0.5 text-sm bg-gray-100 dark:bg-gray-700 text-pink-600 dark:text-pink-400 rounded font-mono",
                        "{c}"
                    }
                });
                idx += 1;
            }
            Event::SoftBreak => {
                elements.push(rsx! { " " });
                idx += 1;
            }
            Event::HardBreak => {
                elements.push(rsx! { br {} });
                idx += 1;
            }
            Event::Rule => {
                elements.push(rsx! {
                    hr { class: "my-4 border-gray-300 dark:border-gray-600" }
                });
                idx += 1;
            }
            // TeX is shown as its source, in its delimiters. There is no math typesetter in the
            // bundle, and dropping the event would lose the formula.
            Event::InlineMath(math) => {
                let m = math.to_string();
                elements.push(rsx! {
                    code { class: "px-1.5 py-0.5 text-sm bg-gray-100 dark:bg-gray-700 rounded font-mono",
                        "${m}$"
                    }
                });
                idx += 1;
            }
            // Display math sits inside a paragraph, so a block `div` would be invalid HTML.
            Event::DisplayMath(math) => {
                let m = math.to_string();
                elements.push(rsx! {
                    code { class: "block my-4 p-4 overflow-x-auto text-sm bg-gray-100 dark:bg-gray-700 rounded font-mono whitespace-pre-wrap",
                        "$${m}$$"
                    }
                });
                idx += 1;
            }
            _ => {
                idx += 1;
            }
        }
    }

    elements
}

/// Render a tag and its contents, returning the element and number of events consumed
fn render_tag(tag: &Tag, events: &[Event]) -> (Element, usize) {
    // Find the matching end tag
    let end_idx = find_end_tag(events);
    let inner_events = &events[1..end_idx];

    match tag {
        Tag::Paragraph => {
            let children = render_events(inner_events);
            (
                rsx! {
                    p { class: "my-3 leading-relaxed text-gray-800 dark:text-gray-200",
                        {children.into_iter()}
                    }
                },
                end_idx + 1,
            )
        }
        Tag::Heading { level, .. } => {
            let children = render_events(inner_events);
            let element = match level {
                pulldown_cmark::HeadingLevel::H1 => rsx! {
                    h1 { class: "text-2xl font-bold mt-6 mb-3 text-gray-900 dark:text-white",
                        {children.into_iter()}
                    }
                },
                pulldown_cmark::HeadingLevel::H2 => rsx! {
                    h2 { class: "text-xl font-semibold mt-5 mb-2.5 text-gray-900 dark:text-white",
                        {children.into_iter()}
                    }
                },
                pulldown_cmark::HeadingLevel::H3 => rsx! {
                    h3 { class: "text-lg font-semibold mt-4 mb-2 text-gray-800 dark:text-gray-100",
                        {children.into_iter()}
                    }
                },
                pulldown_cmark::HeadingLevel::H4 => rsx! {
                    h4 { class: "text-base font-semibold mt-3 mb-1.5 text-gray-800 dark:text-gray-100",
                        {children.into_iter()}
                    }
                },
                _ => rsx! {
                    h5 { class: "text-sm font-semibold mt-2 mb-1 text-gray-700 dark:text-gray-200",
                        {children.into_iter()}
                    }
                },
            };
            (element, end_idx + 1)
        }
        Tag::BlockQuote(_) => {
            let children = render_events(inner_events);
            (
                rsx! {
                    blockquote { class: "pl-4 my-4 border-l-4 border-gray-300 dark:border-gray-600 text-gray-600 dark:text-gray-400 italic",
                        {children.into_iter()}
                    }
                },
                end_idx + 1,
            )
        }
        Tag::CodeBlock(kind) => {
            let lang = match kind {
                CodeBlockKind::Fenced(lang) => lang.to_string(),
                CodeBlockKind::Indented => String::new(),
            };
            let code = extract_text(inner_events);
            let lang_class = if !lang.is_empty() {
                format!("language-{}", lang)
            } else {
                String::new()
            };
            (
                rsx! {
                    pre { class: "my-4 p-4 bg-gray-900 rounded-lg overflow-x-auto",
                        code { class: "text-sm text-gray-100 font-mono {lang_class}",
                            "{code}"
                        }
                    }
                },
                end_idx + 1,
            )
        }
        Tag::List(None) => {
            let children = render_list_items(inner_events, false);
            (
                rsx! {
                    ul { class: "my-3 ml-4 space-y-1 list-disc list-outside text-gray-800 dark:text-gray-200",
                        {children.into_iter()}
                    }
                },
                end_idx + 1,
            )
        }
        Tag::List(Some(start)) => {
            let children = render_list_items(inner_events, true);
            let start_num = *start as i64;
            (
                rsx! {
                    ol { class: "my-3 ml-4 space-y-1 list-decimal list-outside text-gray-800 dark:text-gray-200",
                        start: start_num,
                        {children.into_iter()}
                    }
                },
                end_idx + 1,
            )
        }
        Tag::Item => {
            let children = render_events(inner_events);
            (
                rsx! {
                    li { class: "ml-2",
                        {children.into_iter()}
                    }
                },
                end_idx + 1,
            )
        }
        Tag::Strong => {
            let children = render_events(inner_events);
            (
                rsx! {
                    strong { class: "font-semibold text-gray-900 dark:text-white",
                        {children.into_iter()}
                    }
                },
                end_idx + 1,
            )
        }
        Tag::Emphasis => {
            let children = render_events(inner_events);
            (
                rsx! {
                    em { class: "italic",
                        {children.into_iter()}
                    }
                },
                end_idx + 1,
            )
        }
        Tag::Strikethrough => {
            let children = render_events(inner_events);
            (
                rsx! {
                    s { class: "line-through text-gray-500",
                        {children.into_iter()}
                    }
                },
                end_idx + 1,
            )
        }
        Tag::Link {
            dest_url, title, ..
        } => {
            let children = render_events(inner_events);
            let href = sanitize_url(dest_url);
            let title_attr = title.to_string();
            (
                rsx! {
                    a {
                        class: "text-blue-600 dark:text-blue-400 hover:underline",
                        href: "{href}",
                        title: "{title_attr}",
                        target: "_blank",
                        rel: "noopener noreferrer",
                        {children.into_iter()}
                    }
                },
                end_idx + 1,
            )
        }
        Tag::Image {
            dest_url, title, ..
        } => {
            let alt = extract_text(inner_events);
            let element = match classify_image(dest_url) {
                ImageRender::Inline { src } => {
                    let title_attr = title.to_string();
                    rsx! {
                        img {
                            class: "max-w-full h-auto rounded-lg my-4",
                            src: "{src}",
                            alt: "{alt}",
                            title: "{title_attr}"
                        }
                    }
                }
                ImageRender::Link { href } => {
                    let label = if alt.trim().is_empty() {
                        "[image]".to_string()
                    } else {
                        format!("[image: {alt}]")
                    };
                    rsx! {
                        a {
                            class: "text-blue-600 dark:text-blue-400 hover:underline",
                            href: "{href}",
                            title: "External image (not loaded automatically): {href}",
                            target: "_blank",
                            rel: "noopener noreferrer nofollow",
                            "{label}"
                        }
                    }
                }
            };
            (element, end_idx + 1)
        }
        Tag::Table(_) => {
            let children = render_table_content(inner_events);
            let table = rsx! {
                div { class: "overflow-x-auto my-4",
                    table { class: "min-w-full border-collapse border border-gray-300 dark:border-gray-600",
                        {children.into_iter()}
                    }
                }
            };
            let element = match EXHIBITS.with(std::cell::Cell::get) {
                Some(viewer) => {
                    let data = crate::exhibit::TableData::from_events(inner_events);
                    rsx! {
                        div { class: "k-exhibit k-table-exhibit",
                            {table}
                            {crate::components::table_toolbar(data, viewer)}
                        }
                    }
                }
                None => table,
            };
            (element, end_idx + 1)
        }
        Tag::TableHead => {
            let children = render_events(inner_events);
            (
                rsx! {
                    thead { class: "bg-gray-100 dark:bg-gray-700",
                        {children.into_iter()}
                    }
                },
                end_idx + 1,
            )
        }
        Tag::TableRow => {
            let children = render_events(inner_events);
            (
                rsx! {
                    tr { class: "border-b border-gray-300 dark:border-gray-600",
                        {children.into_iter()}
                    }
                },
                end_idx + 1,
            )
        }
        Tag::TableCell => {
            let children = render_events(inner_events);
            (
                rsx! {
                    td { class: "px-4 py-2 border border-gray-300 dark:border-gray-600",
                        {children.into_iter()}
                    }
                },
                end_idx + 1,
            )
        }
        _ => {
            let children = render_events(inner_events);
            (
                rsx! {
                    span { {children.into_iter()} }
                },
                end_idx + 1,
            )
        }
    }
}

/// Find the index of the matching end tag
fn find_end_tag(events: &[Event]) -> usize {
    let mut depth = 0;
    for (i, event) in events.iter().enumerate() {
        match event {
            Event::Start(_) => depth += 1,
            Event::End(_) => {
                depth -= 1;
                if depth == 0 {
                    return i;
                }
            }
            _ => {}
        }
    }
    events.len() - 1
}

/// Extract plain text from events
fn extract_text(events: &[Event]) -> String {
    let mut text = String::new();
    for event in events {
        match event {
            Event::Text(t) => text.push_str(t),
            Event::Code(c) => text.push_str(c),
            // In the delimiters render_events shows them in.
            Event::InlineMath(m) => {
                text.push('$');
                text.push_str(m);
                text.push('$');
            }
            Event::DisplayMath(m) => {
                text.push_str("$$");
                text.push_str(m);
                text.push_str("$$");
            }
            Event::SoftBreak | Event::HardBreak => text.push('\n'),
            _ => {}
        }
    }
    text
}

/// Render list items from events
fn render_list_items(events: &[Event], _ordered: bool) -> Vec<Element> {
    let mut items: Vec<Element> = Vec::new();
    let mut idx = 0;

    while idx < events.len() {
        match &events[idx] {
            Event::Start(Tag::Item) => {
                let end_idx = find_item_end(&events[idx..]);
                let item_events = &events[idx + 1..idx + end_idx];
                let children = render_events(item_events);
                items.push(rsx! {
                    li { class: "ml-2",
                        {children.into_iter()}
                    }
                });
                idx += end_idx + 1;
            }
            _ => {
                idx += 1;
            }
        }
    }

    items
}

/// Find the end of a list item
fn find_item_end(events: &[Event]) -> usize {
    let mut depth = 0;
    for (i, event) in events.iter().enumerate() {
        match event {
            Event::Start(Tag::Item) => depth += 1,
            Event::End(TagEnd::Item) => {
                depth -= 1;
                if depth == 0 {
                    return i;
                }
            }
            _ => {}
        }
    }
    events.len() - 1
}

/// Render table content
fn render_table_content(events: &[Event]) -> Vec<Element> {
    let mut elements: Vec<Element> = Vec::new();
    let mut idx = 0;

    while idx < events.len() {
        match &events[idx] {
            Event::Start(Tag::TableHead) => {
                // pulldown-cmark puts the header cells directly in TableHead, without a TableRow.
                let end_idx = find_table_section_end(&events[idx..], TagEnd::TableHead);
                let cells = render_table_cells(&events[idx + 1..idx + end_idx], true);
                elements.push(rsx! {
                    thead { class: "bg-gray-100 dark:bg-gray-700",
                        tr { class: "border-b border-gray-300 dark:border-gray-600",
                            {cells.into_iter()}
                        }
                    }
                });
                idx += end_idx + 1;
            }
            Event::Start(Tag::TableRow) => {
                // Body rows
                let end_idx = find_table_section_end(&events[idx..], TagEnd::TableRow);
                let cells = render_table_cells(&events[idx + 1..idx + end_idx], false);
                elements.push(rsx! {
                    tr { class: "border-b border-gray-300 dark:border-gray-600 hover:bg-gray-50 dark:hover:bg-gray-750",
                        {cells.into_iter()}
                    }
                });
                idx += end_idx + 1;
            }
            _ => {
                idx += 1;
            }
        }
    }

    elements
}

/// Render table cells
fn render_table_cells(events: &[Event], is_header: bool) -> Vec<Element> {
    let mut cells: Vec<Element> = Vec::new();
    let mut idx = 0;

    while idx < events.len() {
        match &events[idx] {
            Event::Start(Tag::TableCell) => {
                let end_idx = find_table_section_end(&events[idx..], TagEnd::TableCell);
                let content = render_events(&events[idx + 1..idx + end_idx]);
                if is_header {
                    cells.push(rsx! {
                        th { class: "px-4 py-2 text-left font-semibold border border-gray-300 dark:border-gray-600",
                            {content.into_iter()}
                        }
                    });
                } else {
                    cells.push(rsx! {
                        td { class: "px-4 py-2 border border-gray-300 dark:border-gray-600",
                            {content.into_iter()}
                        }
                    });
                }
                idx += end_idx + 1;
            }
            _ => {
                idx += 1;
            }
        }
    }

    cells
}

/// Find end of table section
fn find_table_section_end(events: &[Event], end_tag: TagEnd) -> usize {
    for (i, event) in events.iter().enumerate() {
        if let Event::End(tag) = event
            && std::mem::discriminant(tag) == std::mem::discriminant(&end_tag)
        {
            return i;
        }
    }
    events.len() - 1
}

#[cfg(test)]
mod tests {
    use super::{ImageRender, classify_image, sanitize_url};
    use pulldown_cmark::{Event, Options, Parser, Tag};

    #[test]
    fn remote_and_relative_images_become_links() {
        for url in [
            "https://evil.example/p?d=secret",
            "http://evil.example/x.png",
            "//evil.example/x.png",
            "/assets/welcome.png",
            "x.png",
        ] {
            assert_eq!(
                classify_image(url),
                ImageRender::Link {
                    href: url.to_string()
                },
                "{url}"
            );
        }
    }

    #[test]
    fn inline_raster_data_images_are_kept() {
        assert_eq!(
            classify_image(" data:image/gif;base64,R0lGODlh "),
            ImageRender::Inline {
                src: "data:image/gif;base64,R0lGODlh".into()
            }
        );
        for url in [
            "data:image/png;base64,iVBORw0KGgo=",
            "data:image/jpeg;base64,/9j/4AAQ",
            "DATA:IMAGE/PNG;BASE64,iVBORw0KGgo=",
            "data:image/webp;base64,UklGRg==",
        ] {
            assert!(
                matches!(classify_image(url), ImageRender::Inline { .. }),
                "{url:?}"
            );
        }
    }

    #[test]
    fn script_capable_or_unknown_data_images_are_neutralised() {
        for url in [
            "data:image/svg+xml;base64,PHN2Zz4=",
            "data:text/html,<b>x</b>",
            "javascript:alert(1)",
            "java\tscript:alert(1)",
            "data:image/png,rawbytes",
        ] {
            assert_eq!(
                classify_image(url),
                ImageRender::Link { href: "#".into() },
                "{url:?}"
            );
        }
    }

    #[test]
    fn markdown_image_events_are_classified() {
        let md = "![chart](data:image/png;base64,iVBORw0KGgo=) and ![x](https://evil.example/?d=1)";
        let got: Vec<ImageRender> = Parser::new_ext(md, Options::all())
            .filter_map(|e| match e {
                Event::Start(Tag::Image { dest_url, .. }) => Some(classify_image(&dest_url)),
                _ => None,
            })
            .collect();
        assert_eq!(
            got,
            vec![
                ImageRender::Inline {
                    src: "data:image/png;base64,iVBORw0KGgo=".into()
                },
                ImageRender::Link {
                    href: "https://evil.example/?d=1".into()
                },
            ]
        );
    }

    #[test]
    fn allows_safe_and_relative_urls() {
        for url in [
            "https://example.com/a?b=c#d",
            "http://example.com",
            "mailto:a@b.com",
            "tel:+123",
            "/relative/path",
            "../up",
            "#section",
            "page?q=a:b",  // colon in query, not a scheme
            "foo/bar:baz", // colon in path, not a scheme
        ] {
            assert_eq!(sanitize_url(url), url, "should pass through: {url}");
        }
    }

    #[test]
    fn blocks_script_bearing_schemes() {
        for url in [
            "javascript:alert(1)",
            "JaVaScript:alert(1)",
            "  javascript:alert(1)  ",
            "java\tscript:alert(1)", // control-char obfuscation
            "java\nscript:alert(1)",
            "data:text/html,<script>alert(1)</script>",
            "vbscript:msgbox(1)",
        ] {
            assert_eq!(sanitize_url(url), "#", "should be neutralized: {url:?}");
        }
    }
}

#[cfg(test)]
mod render_tests {
    //! What render_markdown draws, as an HTML string. `html` walks the Element it returns: no
    //! whitespace between nodes; `"` `&` `'` `<` `>` in text and attribute values written as
    //! &#34; &#38; &#39; &#60; &#62;; integer attributes unquoted. The markdown has no components
    //! or event handlers, so the tree needs no VirtualDom. One test renders every document through
    //! dioxus-ssr (a dev-dependency) in a VirtualDom and requires the same string. render_markdown
    //! hands text to Dioxus unescaped: the &#34;/&#38; forms in the expectations are the walker's
    //! and dioxus-ssr's serialisation, and pin that the characters survive as text.
    use super::render_markdown;
    use dioxus::dioxus_core::{
        Attribute, AttributeValue, DynamicNode, TemplateAttribute, TemplateNode, VNode,
    };
    use dioxus::prelude::{Element, VirtualDom};

    fn escaped(text: &str, out: &mut String) {
        for c in text.chars() {
            match c {
                '"' => out.push_str("&#34;"),
                '&' => out.push_str("&#38;"),
                '\'' => out.push_str("&#39;"),
                '<' => out.push_str("&#60;"),
                '>' => out.push_str("&#62;"),
                c => out.push(c),
            }
        }
    }

    fn write_attribute(attribute: &Attribute, out: &mut String) {
        match &attribute.value {
            AttributeValue::Text(value) => {
                out.push_str(&format!(" {}=\"", attribute.name));
                escaped(value, out);
                out.push('"');
            }
            AttributeValue::Int(value) => out.push_str(&format!(" {}={value}", attribute.name)),
            other => panic!("attribute {}: unexpected value {other:?}", attribute.name),
        }
    }

    fn write_dynamic(node: &DynamicNode, out: &mut String) {
        match node {
            DynamicNode::Text(text) => escaped(&text.value, out),
            DynamicNode::Fragment(nodes) => nodes.iter().for_each(|n| write_vnode(n, out)),
            DynamicNode::Placeholder(_) => {}
            DynamicNode::Component(c) => panic!("unexpected component {}", c.name),
        }
    }

    fn write_template(node: &TemplateNode, vnode: &VNode, out: &mut String) {
        match node {
            TemplateNode::Element {
                tag,
                attrs,
                children,
                ..
            } => {
                out.push_str(&format!("<{tag}"));
                for attribute in attrs.iter() {
                    match attribute {
                        TemplateAttribute::Static { name, value, .. } => {
                            out.push_str(&format!(" {name}=\""));
                            escaped(value, out);
                            out.push('"');
                        }
                        TemplateAttribute::Dynamic { id } => vnode.dynamic_attrs[*id]
                            .iter()
                            .for_each(|a| write_attribute(a, out)),
                    }
                }
                out.push('>');
                children.iter().for_each(|c| write_template(c, vnode, out));
                out.push_str(&format!("</{tag}>"));
            }
            TemplateNode::Text { text } => escaped(text, out),
            TemplateNode::Dynamic { id } => write_dynamic(&vnode.dynamic_nodes[*id], out),
        }
    }

    fn write_vnode(vnode: &VNode, out: &mut String) {
        vnode
            .template
            .roots
            .iter()
            .for_each(|root| write_template(root, vnode, out));
    }

    fn html(md: &str) -> String {
        let element = render_markdown(md).expect("render_markdown returns a node");
        let mut out = String::new();
        write_vnode(&element, &mut out);
        out
    }

    /// What dioxus-ssr renders for `md`, inside a VirtualDom as in the app.
    fn ssr_html(md: &str) -> String {
        fn app(md: String) -> Element {
            render_markdown(&md)
        }
        let mut dom = VirtualDom::new_with_props(app, md.to_string());
        dom.rebuild_in_place();
        dioxus_ssr::render(&dom)
    }

    /// Every document the tests below render, so the walker can be checked against dioxus-ssr.
    const DOCUMENTS: &[&str] = &[
        "A **bold** and *em* word with `code` & <5.",
        "```r\nlm(y ~ x, data = d)\n```\n",
        "[docs](javascript:alert(1)) and [CRAN](https://cran.r-project.org) \
         ![chart](https://evil.example/c.png?d=1)",
        "3. fit\n4. test\n",
        "<script>alert(1)</script>\n\nok <b>bold</b>\n",
        "| Variable | Estimate | SE |\n|---|---:|---:|\n| sqft | 0.4812 | 0.0123 |\n| Größe | -1.07 | 0.31 |\n",
        "Fit: $\\hat\\beta_1 = 0.48$ and\n\n$$R^2 = 0.71$$\n",
        "Run `p2a reg ols` with --robust hc1 on \"sales\" and 'grunfeld'.",
        "- [ ] check residuals\n- [x] fit model\n",
        "![$x$](https://example.org/c.png)",
    ];

    /// The tests below read the walker's string; it must be what the app's renderer draws.
    #[test]
    fn test_render_markdown_walker_matches_dioxus_ssr() {
        for md in DOCUMENTS {
            assert_eq!(html(md), ssr_html(md), "document {md:?}");
        }
    }

    /// `html` without its `class="..."` attributes: the Tailwind classes are styling, and these
    /// tests check structure. An escaped value never contains a raw `"`.
    fn strip_classes(html: &str) -> String {
        let mut out = String::with_capacity(html.len());
        let mut rest = html;
        while let Some((head, tail)) = rest.split_once(" class=\"") {
            out.push_str(head);
            rest = tail.split_once('"').map_or("", |(_, after)| after);
        }
        out.push_str(rest);
        out
    }

    fn structure(md: &str) -> String {
        strip_classes(&html(md))
    }

    #[test]
    fn test_render_markdown_inline_formatting_keeps_special_characters() {
        let out = structure("A **bold** and *em* word with `code` & <5.");
        assert!(
            out.contains(
                "<p>A <strong>bold</strong> and <em>em</em> word with <code>code</code> &#38; &#60;5.</p>"
            ),
            "{out}"
        );
    }

    #[test]
    fn test_render_markdown_code_block_keeps_text_and_language() {
        let raw = html("```r\nlm(y ~ x, data = d)\n```\n");
        assert!(
            strip_classes(&raw).contains("<pre><code>lm(y ~ x, data = d)\n</code></pre>"),
            "{raw}"
        );
        assert!(
            raw.contains("class=\"text-sm text-gray-100 font-mono language-r\""),
            "{raw}"
        );
    }

    #[test]
    fn test_render_markdown_sanitises_links_and_remote_images() {
        let raw = html(
            "[docs](javascript:alert(1)) and [CRAN](https://cran.r-project.org) \
             ![chart](https://evil.example/c.png?d=1)",
        );
        assert!(raw.contains(" href=\"#\""), "{raw}");
        assert!(
            raw.contains(" href=\"https://cran.r-project.org\""),
            "{raw}"
        );
        assert!(
            raw.contains(" href=\"https://evil.example/c.png?d=1\""),
            "{raw}"
        );
        assert!(raw.contains(">[image: chart]</a>"), "{raw}");
        assert!(!raw.contains("javascript"), "{raw}");
        assert!(!raw.contains("<img"), "{raw}");
    }

    #[test]
    fn test_render_markdown_ordered_list_keeps_its_start() {
        let out = structure("3. fit\n4. test\n");
        assert!(
            out.contains("<ol start=3><li>fit</li><li>test</li></ol>"),
            "{out}"
        );
    }

    #[test]
    fn test_render_markdown_drops_raw_html() {
        let raw = html("<script>alert(1)</script>\n\nok <b>bold</b>\n");
        assert!(
            !raw.contains("<script") && !raw.contains("alert") && !raw.contains("<b>"),
            "{raw}"
        );
        assert!(strip_classes(&raw).contains("<p>ok bold</p>"), "{raw}");
    }

    /// pulldown-cmark 0.12 puts the header cells directly in TableHead (no TableRow).
    #[test]
    fn test_render_markdown_table_has_header_row() {
        let out = structure(
            "| Variable | Estimate | SE |\n|---|---:|---:|\n| sqft | 0.4812 | 0.0123 |\n| Größe | -1.07 | 0.31 |\n",
        );
        assert!(
            out.contains("<thead><tr><th>Variable</th><th>Estimate</th><th>SE</th></tr></thead>"),
            "{out}"
        );
        assert!(
            out.contains(
                "<tr><td>sqft</td><td>0.4812</td><td>0.0123</td></tr><tr><td>Größe</td><td>-1.07</td><td>0.31</td></tr></table>"
            ),
            "{out}"
        );
    }

    /// InlineMath and DisplayMath events were skipped, so formulas vanished.
    #[test]
    fn test_render_markdown_keeps_math_as_tex_source() {
        let out = structure("Fit: $\\hat\\beta_1 = 0.48$ and\n\n$$R^2 = 0.71$$\n");
        assert!(
            out.contains("<p>Fit: <code>$\\hat\\beta_1 = 0.48$</code> and</p>"),
            "{out}"
        );
        assert!(out.contains("<p><code>$$R^2 = 0.71$$</code></p>"), "{out}");
    }

    /// Two amounts in one paragraph were read as inline math: everything between `$894` and
    /// `$1,345` showed as TeX source in a code span, and the bold around each amount broke.
    #[test]
    fn test_render_markdown_keeps_dollar_amounts_as_text() {
        let out = structure(
            "The ATT of **$894 (p = 0.22)** rests on it; the adjusted **$1,345 (p = 0.074)** holds.",
        );
        assert!(!out.contains("<code>"), "{out}");
        assert!(out.contains("<strong>$894 (p = 0.22)</strong>"), "{out}");
        assert!(out.contains("<strong>$1,345 (p = 0.074)</strong>"), "{out}");
    }

    /// Math next to amounts still renders as math.
    #[test]
    fn test_render_markdown_keeps_math_next_to_dollar_amounts() {
        let out = structure("Fit $\\beta = 0.4$ at a cost of $5 and $10.");
        assert!(out.contains("<code>$\\beta = 0.4$</code>"), "{out}");
        assert!(out.contains("at a cost of $5 and $10."), "{out}");
    }

    /// Image alt text dropped InlineMath and DisplayMath, so `![$x$](...)` read `[image: ]`.
    #[test]
    fn test_render_markdown_image_alt_keeps_math() {
        let raw = html("![$x$](https://example.org/c.png)");
        assert!(raw.contains(">[image: $x$]</a>"), "{raw}");
        let raw = html("![a $$y$$ b](data:image/png;base64,iVBORw0KGgo=)");
        assert!(raw.contains(" alt=\"a $$y$$ b\""), "{raw}");
    }

    /// Smart punctuation turned `--robust` into an en dash and straight quotes into curly ones, so
    /// commands copied from an answer broke.
    #[test]
    fn test_render_markdown_keeps_flags_and_quotes() {
        let out = structure("Run `p2a reg ols` with --robust hc1 on \"sales\" and 'grunfeld'.");
        assert!(
            out.contains("with --robust hc1 on &#34;sales&#34; and &#39;grunfeld&#39;."),
            "{out}"
        );
    }

    /// With task lists enabled, the [ ] / [x] marker events were skipped. Without the extension the
    /// markers are plain text.
    #[test]
    fn test_render_markdown_keeps_task_markers() {
        let out = structure("- [ ] check residuals\n- [x] fit model\n");
        assert!(
            out.contains("<li>[ ] check residuals</li><li>[x] fit model</li>"),
            "{out}"
        );
    }
}

#[cfg(test)]
mod timing {
    use super::*;
    use std::time::Instant;

    /// extract_text before the math arms.
    fn base_extract_text(events: &[Event]) -> String {
        let mut text = String::new();
        for event in events {
            match event {
                Event::Text(t) => text.push_str(t),
                Event::Code(c) => text.push_str(c),
                Event::SoftBreak | Event::HardBreak => text.push('\n'),
                _ => {}
            }
        }
        text
    }

    fn median(mut v: Vec<f64>) -> f64 {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    }

    /// 3 warm-ups, then 31 interleaved runs; medians in ms.
    fn time_pair(mut base: impl FnMut() -> usize, mut head: impl FnMut() -> usize) -> (f64, f64) {
        for _ in 0..3 {
            std::hint::black_box(base());
            std::hint::black_box(head());
        }
        let (mut b, mut h) = (Vec::new(), Vec::new());
        for _ in 0..31 {
            let t = Instant::now();
            std::hint::black_box(base());
            b.push(t.elapsed().as_secs_f64() * 1e3);
            let t = Instant::now();
            std::hint::black_box(head());
            h.push(t.elapsed().as_secs_f64() * 1e3);
        }
        (median(b), median(h))
    }

    /// Mixed markdown of about `bytes` bytes: headings, a table, code, math, images with alt.
    fn document(bytes: usize) -> String {
        let block = "## Results\n\nThe fit is *good*: $\\hat\\beta = 0.48$ and\n\n$$R^2 = 0.71$$\n\n\
                     | Variable | Estimate |\n|---|---:|\n| sqft | 0.4812 |\n\n\
                     ```r\nlm(y ~ x)\n```\n\n![a $x$ plot](data:image/png;base64,iVBORw0KGgo=)\n\n";
        block.repeat(bytes / block.len() + 1)
    }

    #[test]
    #[ignore = "benchmark; times render_markdown and the image-alt text extraction against the base"]
    fn time_render_markdown() {
        for bytes in [1_000, 10_000, 100_000] {
            let md = document(bytes);
            let events: Vec<Event> = Parser::new_ext(&md, markdown_options()).collect();
            let (mb, mh) = time_pair(
                || base_extract_text(&events).len(),
                || extract_text(&events).len(),
            );
            println!(
                "TIMING extract_text over all events {bytes} B: base {mb:.4} ms, head {mh:.4} ms, head/base {:.3}",
                mh / mb
            );
            let (r1, r2) = time_pair(
                || render_markdown(&md).map_or(0, |_| 1),
                || render_markdown(&md).map_or(0, |_| 1),
            );
            println!("TIMING render_markdown {bytes} B: {r1:.4} ms / {r2:.4} ms (head, twice)");
        }
    }
}
