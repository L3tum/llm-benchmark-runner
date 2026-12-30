use std::time::Duration;

/// Format a Duration as "H:MM:SS" or "MM:SS"
#[must_use]
pub fn format_duration(d: Duration) -> String {
    let secs = d.as_secs();
    if secs >= 3600 {
        let h = secs / 3600;
        let m = (secs % 3600) / 60;
        let s = secs % 60;
        format!("{h}:{m:02}:{s:02}")
    } else {
        let m = secs / 60;
        let s = secs % 60;
        format!("{m:01}:{s:02}")
    }
}

/// Build a comparison report filename from a title and fallback index.
#[must_use]
pub fn comparison_filename(title: &str, idx: usize) -> String {
    let slug = slugify(title);
    if slug.is_empty() {
        format!("comparison-{idx}.html")
    } else {
        format!("comparison-{slug}.html")
    }
}

/// Convert a human-readable title into a URL-safe slug (e.g., "Q4 vs Q5" → "q4-vs-q5")
#[must_use]
pub fn slugify(title: &str) -> String {
    title
        .to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric() || c.is_whitespace() || *c == '-')
        .map(|c| if c.is_whitespace() { '-' } else { c })
        .collect::<String>()
        .split('-')
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("-")
}

#[cfg(test)]
mod slugify_tests {
    use super::*;

    #[test]
    fn slugify_preserves_alphanumeric_and_dashes() {
        assert_eq!(slugify("hello-world"), "hello-world");
        assert_eq!(slugify("abc123"), "abc123");
    }

    #[test]
    fn slugify_replaces_whitespace_with_dashes() {
        assert_eq!(slugify("hello world"), "hello-world");
        assert_eq!(slugify("foo  bar"), "foo-bar");
    }

    #[test]
    fn slugify_strips_special_characters() {
        assert_eq!(slugify("hello!@#world"), "helloworld");
        // '&' and ':' are stripped (not turned into dashes), space becomes a dash.
        assert_eq!(slugify("Q&A: Test"), "qa-test");
    }

    #[test]
    fn slugify_collapses_multiple_dashes() {
        assert_eq!(slugify("a---b"), "a-b");
        assert_eq!(slugify("hello   world"), "hello-world");
    }

    #[test]
    fn slugify_lowercase() {
        assert_eq!(slugify("Hello World"), "hello-world");
        assert_eq!(slugify("UPPER CASE"), "upper-case");
    }

    #[test]
    fn slugify_empty_string() {
        assert_eq!(slugify(""), "");
    }

    #[test]
    fn slugify_unicode() {
        // Unicode letters (é, ö) are alphanumeric and preserved; only non-alphanumeric stripped.
        assert_eq!(slugify("héllo wörld"), "héllo-wörld");
        assert_eq!(slugify("héllo!@#world"), "hélloworld");
    }
}

#[cfg(test)]
mod format_duration_tests {
    use super::*;

    #[test]
    fn format_duration_under_hour() {
        assert_eq!(format_duration(Duration::from_secs(0)), "0:00");
        assert_eq!(format_duration(Duration::from_secs(59)), "0:59");
        assert_eq!(format_duration(Duration::from_mins(1)), "1:00");
        assert_eq!(format_duration(Duration::from_secs(123)), "2:03");
        assert_eq!(format_duration(Duration::from_secs(3599)), "59:59");
    }

    #[test]
    fn format_duration_hours() {
        assert_eq!(format_duration(Duration::from_hours(1)), "1:00:00");
        assert_eq!(format_duration(Duration::from_secs(3661)), "1:01:01");
        assert_eq!(format_duration(Duration::from_secs(7290)), "2:01:30");
    }
}
