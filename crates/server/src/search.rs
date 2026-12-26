//! Search-first (`--search`): before a chat reply, the user's last message is searched on
//! Google News and the headlines found go into that message, ahead of the question, so a model
//! that knows nothing after its training can answer from them. The model is never asked to call
//! a tool. The feed is read here with a small parser of RSS's few tags, not an XML library.

use serde_json::{Value, json};
#[cfg(feature = "search")]
use std::time::Duration;
use std::time::{SystemTime, UNIX_EPOCH};

/// Google News's search feed.
pub const GOOGLE_NEWS: &str = "https://news.google.com/rss/search";
/// A try's time, and how much of it finding the feed's address and connecting may each take. A slow
/// feed costs the reply two tries at most; then it is written without headlines.
#[cfg(feature = "search")]
const TIMEOUT: Duration = Duration::from_secs(4);
#[cfg(feature = "search")]
const CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
/// How much of the user's message is searched for: a pasted page is not a query.
const MAX_QUERY_CHARS: usize = 300;

pub struct Search {
    /// The feed's URL: Google News, or a local one in the tests (`--search-url`).
    pub url: String,
    /// Google's `hl`: the edition's language, such as `en-TZ` or `sw`.
    pub lang: String,
    /// Google's `gl`: the edition's country, such as `TZ`.
    pub country: String,
    /// Headlines put into the prompt.
    pub results: usize,
    /// Only stories from the last this many days.
    pub days: u32,
    #[cfg(feature = "search")]
    agent: ureq::Agent,
}

#[derive(Debug, PartialEq)]
pub struct Article {
    pub title: String,
    /// The outlet, as the feed names it.
    pub source: String,
    /// As `24 Dec 2026`, or empty where the feed gives none.
    pub date: String,
    pub link: String,
}

impl Article {
    pub fn to_json(&self) -> Value {
        json!({"title": self.title, "source": self.source, "date": self.date, "link": self.link})
    }
}

impl Search {
    #[cfg(feature = "search")]
    pub fn new(
        url: String,
        lang: String,
        country: String,
        results: usize,
        days: u32,
    ) -> Result<Self, String> {
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(TIMEOUT))
            .timeout_resolve(Some(CONNECT_TIMEOUT))
            .timeout_connect(Some(CONNECT_TIMEOUT))
            .build();
        Ok(Search {
            url,
            lang,
            country,
            results,
            days,
            agent: config.into(),
        })
    }

    #[cfg(not(feature = "search"))]
    pub fn new(_: String, _: String, _: String, _: usize, _: u32) -> Result<Self, String> {
        Err("--search needs rli-server built with --features search".into())
    }

    /// Google's `ceid`, which must agree with `hl` and `gl`: `TZ:en` for `en-TZ` in Tanzania.
    fn ceid(&self) -> String {
        let lang = self.lang.split('-').next().unwrap_or_default();
        format!("{}:{lang}", self.country)
    }

    /// The headlines for `query`, newest as the feed ranks them. A failed request is tried once more.
    pub fn find(&self, query: &str) -> Result<Vec<Article>, String> {
        let query: String = query.chars().take(MAX_QUERY_CHARS).collect();
        let params = [
            ("q", format!("{} when:{}d", query.trim(), self.days)),
            ("hl", self.lang.clone()),
            ("gl", self.country.clone()),
            ("ceid", self.ceid()),
        ];
        let feed = self.get(&params).or_else(|first| {
            self.get(&params)
                .map_err(|second| format!("{first}, then {second}"))
        })?;
        Ok(parse_feed(&feed, self.results))
    }

    /// The feed's text for these query parameters.
    #[cfg(feature = "search")]
    fn get(&self, params: &[(&str, String)]) -> Result<String, String> {
        let mut req = self.agent.get(&self.url);
        for (k, v) in params {
            req = req.query(k, v);
        }
        let mut resp = req.call().map_err(|e| e.to_string())?;
        resp.body_mut().read_to_string().map_err(|e| e.to_string())
    }

    #[cfg(not(feature = "search"))]
    fn get(&self, _: &[(&str, String)]) -> Result<String, String> {
        Err(format!(
            "{}: rli-server was built without --features search",
            self.url
        ))
    }

    /// The edition is Swahili, so the prompt around the headlines is too.
    pub fn swahili(&self) -> bool {
        self.lang == "sw" || self.lang.starts_with("sw-")
    }
}

/// Up to `max` articles from an RSS feed's `<item>`s. Items without a title are skipped.
pub fn parse_feed(xml: &str, max: usize) -> Vec<Article> {
    let mut out = Vec::new();
    let mut rest = xml;
    while out.len() < max {
        let Some(start) = rest.find("<item>").or_else(|| rest.find("<item ")) else {
            break;
        };
        let Some(len) = rest[start..].find("</item>") else {
            break;
        };
        let item = &rest[start..start + len];
        rest = &rest[start + len..];
        let Some(mut title) = tag(item, "title").filter(|t| !t.is_empty()) else {
            continue;
        };
        let source = tag(item, "source").unwrap_or_default();
        // Google's titles end with " - <outlet>", which `source` already gives.
        if !source.is_empty()
            && let Some(t) = title.strip_suffix(&format!(" - {source}"))
        {
            title = t.to_owned();
        }
        out.push(Article {
            title,
            source,
            date: tag(item, "pubDate")
                .map(|d| short_date(&d))
                .unwrap_or_default(),
            link: tag(item, "link").unwrap_or_default(),
        });
    }
    out
}

/// The text of the first `<name>` element in `xml`, CDATA unwrapped and entities decoded.
fn tag(xml: &str, name: &str) -> Option<String> {
    let open = format!("<{name}");
    let mut at = 0;
    let body_start = loop {
        let i = at + xml[at..].find(&open)?;
        let after = &xml[i + open.len()..];
        // `<title>` must not match `<titles>`.
        match after.chars().next() {
            Some('>') => break i + open.len() + 1,
            Some(c) if c.is_whitespace() => break i + open.len() + after.find('>')? + 1,
            _ => at = i + open.len(),
        }
    };
    let end = body_start + xml[body_start..].find(&format!("</{name}>"))?;
    let text = xml[body_start..end].trim();
    let text = text
        .strip_prefix("<![CDATA[")
        .and_then(|t| t.strip_suffix("]]>"))
        .map_or_else(|| decode(text), str::to_owned);
    Some(text.trim().to_owned())
}

/// XML's five named entities and numeric references; anything else is left as written.
fn decode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        rest = &rest[i..];
        let Some(semi) = rest[..rest.len().min(12)].find(';') else {
            out.push('&');
            rest = &rest[1..];
            continue;
        };
        let name = &rest[1..semi];
        let c = match name {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            _ => name
                .strip_prefix("#x")
                .or_else(|| name.strip_prefix("#X"))
                .map_or_else(
                    || name.strip_prefix('#').and_then(|n| n.parse().ok()),
                    |h| u32::from_str_radix(h, 16).ok(),
                )
                .and_then(char::from_u32),
        };
        match c {
            Some(c) => {
                out.push(c);
                rest = &rest[semi + 1..];
            }
            None => {
                out.push('&');
                rest = &rest[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// `Thu, 24 Dec 2026 04:30:00 GMT` -> `24 Dec 2026`; another form is kept whole.
fn short_date(d: &str) -> String {
    let words: Vec<&str> = d
        .split(',')
        .next_back()
        .unwrap_or(d)
        .split_whitespace()
        .collect();
    if words.len() >= 3 && words[0].parse::<u8>().is_ok() && words[2].parse::<u16>().is_ok() {
        words[..3].join(" ")
    } else {
        d.trim().to_owned()
    }
}

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const MIEZI: [&str; 12] = [
    "Januari", "Februari", "Machi", "Aprili", "Mei", "Juni", "Julai", "Agosti", "Septemba",
    "Oktoba", "Novemba", "Desemba",
];

/// Today in UTC as (year, month 1-12, day), from days since 1970 (Howard Hinnant's
/// `civil_from_days`), so the server needs no date library for it.
pub fn today() -> (i64, usize, u32) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    civil((secs / 86_400) as i64)
}

fn civil(days: i64) -> (i64, usize, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as usize;
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

/// The user's message with today's date and the headlines before it, and the instruction to
/// answer from them only.
pub fn prompt(
    question: &str,
    articles: &[Article],
    swahili: bool,
    today: (i64, usize, u32),
) -> String {
    let (year, month, day) = today;
    let mut s = if swahili {
        format!(
            "Leo ni tarehe {day} {} {year}. Vichwa vya habari za hivi karibuni:\n",
            MIEZI[month - 1]
        )
    } else {
        format!(
            "Today is {day} {} {year}. Recent news headlines:\n",
            MONTHS[month - 1]
        )
    };
    for (i, a) in articles.iter().enumerate() {
        let when = [a.date.as_str(), a.source.as_str()]
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(", ");
        if when.is_empty() {
            s += &format!("{}. {}\n", i + 1, a.title);
        } else {
            s += &format!("{}. ({when}) {}\n", i + 1, a.title);
        }
    }
    s += if swahili {
        "\nJibu kwa kutumia habari hizi tu. Kama hazisemi, jibu kwamba hujui.\nSwali: "
    } else {
        "\nAnswer using only these headlines. If they don't say, answer that you don't know.\nQuestion: "
    };
    s += question.trim();
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    const FEED: &str = r#"<?xml version="1.0" encoding="UTF-8"?><rss version="2.0"><channel>
<title>"Bank of Tanzania" - Google News</title>
<item><title>Bank of Tanzania insists on December 31 deadline &amp; more - The Citizen</title>
<link>https://news.google.com/rss/articles/abc?oc=5</link>
<pubDate>Thu, 24 Dec 2026 04:30:00 GMT</pubDate>
<source url="https://www.thecitizen.co.tz">The Citizen</source></item>
<item><title><![CDATA[Tourism & "cashless" payments]]></title><pubDate>bad date</pubDate></item>
<item><title></title></item>
<item><title>Third &#8220;story&#8221; &#x2014; here</title></item>
</channel></rss>"#;

    #[test]
    fn feed_items_give_title_outlet_date_and_link() {
        let a = parse_feed(FEED, 10);
        assert_eq!(a.len(), 3, "the empty title is skipped");
        assert_eq!(
            a[0],
            Article {
                title: "Bank of Tanzania insists on December 31 deadline & more".into(),
                source: "The Citizen".into(),
                date: "24 Dec 2026".into(),
                link: "https://news.google.com/rss/articles/abc?oc=5".into(),
            }
        );
        assert_eq!(a[1].title, r#"Tourism & "cashless" payments"#);
        assert_eq!((a[1].source.as_str(), a[1].date.as_str()), ("", "bad date"));
        assert_eq!(a[2].title, "Third \u{201c}story\u{201d} \u{2014} here");
    }

    #[test]
    fn feed_reading_stops_at_the_limit_and_survives_junk() {
        assert_eq!(parse_feed(FEED, 1).len(), 1);
        assert!(parse_feed("", 5).is_empty());
        assert!(parse_feed("<item><title>no end", 5).is_empty());
        assert!(parse_feed("<rss><channel><title>x</title></channel></rss>", 5).is_empty());
    }

    #[test]
    fn unknown_entities_and_bare_ampersands_stay_as_written() {
        assert_eq!(decode("a & b &nbsp; &#xZZ; &amp;"), "a & b &nbsp; &#xZZ; &");
    }

    #[test]
    fn days_since_1970_become_dates() {
        assert_eq!(civil(0), (1970, 1, 1));
        assert_eq!(civil(20_811), (2026, 12, 24));
        assert_eq!(civil(11_016), (2000, 2, 29));
    }

    #[test]
    fn the_prompt_dates_and_numbers_the_headlines_before_the_question() {
        let a = parse_feed(FEED, 2);
        let p = prompt("  What did the bank say? ", &a, false, (2026, 12, 24));
        assert_eq!(
            p,
            "Today is 24 December 2026. Recent news headlines:\n\
             1. (24 Dec 2026, The Citizen) Bank of Tanzania insists on December 31 deadline & more\n\
             2. (bad date) Tourism & \"cashless\" payments\n\
             \nAnswer using only these headlines. If they don't say, answer that you don't know.\n\
             Question: What did the bank say?"
        );
        let p = prompt("Habari?", &a[..1], true, (2026, 12, 24));
        assert!(p.starts_with("Leo ni tarehe 24 Desemba 2026."));
        assert!(p.ends_with("Swali: Habari?"));
    }

    #[test]
    fn the_edition_id_follows_language_and_country() {
        let s = |lang: &str| Search {
            url: String::new(),
            lang: lang.into(),
            country: "TZ".into(),
            results: 6,
            days: 7,
            #[cfg(feature = "search")]
            agent: ureq::Agent::new_with_defaults(),
        };
        assert_eq!(s("en-TZ").ceid(), "TZ:en");
        assert_eq!(s("sw").ceid(), "TZ:sw");
        assert!(s("sw").swahili() && !s("en-TZ").swahili());
    }
}
