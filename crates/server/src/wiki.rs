//! Wikipedia lookup, English and Swahili: the openings of the articles Wikipedia's own search finds,
//! from its public API (one request a lookup). `--wiki-tool` offers it to the model as the chat page's
//! `search_wikipedia` tool (`/v1/wiki`), so only the model's search words leave the server; `--wiki`
//! looks up the user's last message before each chat reply, as `--search` does for the news.
//! A question that reads as Swahili is looked up on Swahili Wikipedia first, then on English.
//! The top article also gets exact facts from Wikidata (heights, dates, places: see `wikidata`).

use crate::wikidata;
use serde_json::{Value, json};
#[cfg(feature = "search")]
use std::time::Duration;

/// The API of a language's Wikipedia: `{lang}` becomes `en` or `sw`.
pub const WIKIPEDIA: &str = "https://{lang}.wikipedia.org/w/api.php";
/// Wikimedia asks automated clients to say who they are, with a way to reach them.
#[cfg(feature = "search")]
const USER_AGENT: &str = concat!(
    "novaki-rli/",
    env!("CARGO_PKG_VERSION"),
    " (https://github.com/trustone-tz/minigpt-serve)"
);
/// As for the news: a slow lookup costs the reply two tries at most.
#[cfg(feature = "search")]
const TIMEOUT: Duration = Duration::from_secs(4);
#[cfg(feature = "search")]
const CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
/// A question, not a pasted page.
const MAX_QUERY_CHARS: usize = 300;

pub struct Wiki {
    /// [`WIKIPEDIA`], or a local server in the tests (`--wiki-url`).
    pub url: String,
    /// Articles a lookup gives.
    pub results: usize,
    /// How much of each article's opening, in characters.
    pub chars: usize,
    /// [`wikidata::WIKIDATA`], or a local server in the tests (`--wikidata-url`).
    pub data_url: String,
    #[cfg(feature = "search")]
    agent: ureq::Agent,
}

#[derive(Debug, PartialEq)]
pub struct Page {
    pub title: String,
    /// The opening section as plain text, cut at a sentence's end near `chars`.
    pub text: String,
    pub link: String,
    /// `en` or `sw`.
    pub lang: String,
    /// Its Wikidata item, such as Q309098; empty if it has none.
    pub item: String,
    /// "Name: value" lines from Wikidata, in the article's language: the top article only.
    pub facts: Vec<String>,
}

impl Page {
    /// As the news's articles, so the chat page lists both the same way.
    pub fn to_json(&self) -> Value {
        let mut v = json!({"title": self.title, "source": format!("Wikipedia ({})", self.lang),
            "date": "", "link": self.link, "text": self.text});
        if !self.facts.is_empty() {
            v["facts"] = json!(self.facts);
            v["facts_link"] = json!(format!("https://www.wikidata.org/wiki/{}", self.item));
        }
        v
    }
}

impl Wiki {
    #[cfg(feature = "search")]
    pub fn new(
        url: String,
        data_url: String,
        results: usize,
        chars: usize,
    ) -> Result<Self, String> {
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(TIMEOUT))
            .timeout_resolve(Some(CONNECT_TIMEOUT))
            .timeout_connect(Some(CONNECT_TIMEOUT))
            .user_agent(USER_AGENT)
            .build();
        Ok(Wiki {
            url,
            results,
            chars,
            data_url,
            agent: config.into(),
        })
    }

    #[cfg(not(feature = "search"))]
    pub fn new(_: String, _: String, _: usize, _: usize) -> Result<Self, String> {
        Err("--wiki and --wiki-tool need rli-server built with --features search".into())
    }

    /// The articles for `query`: on Swahili Wikipedia first when it or `question` (the user's message,
    /// which a model's few search words may not show) reads as Swahili, then on English. Wikipedia's
    /// search wants every word to match, so a question goes without its question words ("ni upi",
    /// "how tall is"), and failing that as its names alone.
    pub fn find(&self, query: &str, question: &str) -> Result<Vec<Page>, String> {
        let query: String = query.chars().take(MAX_QUERY_CHARS).collect();
        let tries = search_terms(&query);
        let langs: &[&str] = if swahili(&query) || swahili(question) {
            &["sw", "en"]
        } else {
            &["en"]
        };
        for lang in langs {
            for terms in &tries {
                let mut found = self.find_in(lang, terms)?;
                if let Some(top) = found.first_mut() {
                    // Facts are an extra: without them (Wikidata slow or down) the article still answers.
                    top.facts = self.facts(&top.item, top.lang == "sw").unwrap_or_default();
                    return Ok(found);
                }
            }
        }
        Ok(Vec::new())
    }

    /// The Wikidata facts for `item`: its statements, then the names of the things they point to.
    fn facts(&self, item: &str, sw: bool) -> Result<Vec<String>, String> {
        if !item.starts_with('Q') || !item[1..].chars().all(|c| c.is_ascii_digit()) {
            return Ok(Vec::new());
        }
        let claims = [
            ("action", "wbgetentities"),
            ("format", "json"),
            ("ids", item),
            ("props", "claims"),
        ];
        let entity = serde_json::from_str::<Value>(&self.get(&self.data_url, &claims)?)
            .map_err(|e| e.to_string())?["entities"][item]
            .take();
        let ids = wikidata::value_items(&entity);
        let names = if ids.is_empty() {
            Default::default()
        } else {
            // The API takes at most 50 ids a request; MAX_FACTS × MAX_VALUES stays under that.
            let ids = ids.join("|");
            let labels = [
                ("action", "wbgetentities"),
                ("format", "json"),
                ("ids", &ids),
                ("props", "labels"),
                ("languages", if sw { "sw|en" } else { "en" }),
            ];
            let v: Value = serde_json::from_str(&self.get(&self.data_url, &labels)?)
                .map_err(|e| e.to_string())?;
            wikidata::labels(&v, sw)
        };
        Ok(wikidata::facts(&entity, &names, sw))
    }

    /// One language's search; a failed request is tried once more.
    fn find_in(&self, lang: &str, query: &str) -> Result<Vec<Page>, String> {
        let url = self.url.replace("{lang}", lang);
        let n = self.results.to_string();
        let params = [
            ("action", "query"),
            ("format", "json"),
            ("formatversion", "2"),
            ("generator", "search"),
            ("gsrsearch", query),
            ("gsrlimit", &n),
            ("prop", "extracts|info|pageprops"),
            ("ppprop", "wikibase_item"),
            ("exintro", "1"),
            ("explaintext", "1"),
            ("exlimit", &n),
            ("inprop", "url"),
            ("redirects", "1"),
        ];
        let search = || {
            let v: Value =
                serde_json::from_str(&self.get(&url, &params)?).map_err(|e| e.to_string())?;
            // Such as a search that is too busy, sent with status 200.
            match v["error"]["code"].as_str() {
                Some(code) => Err(code.to_string()),
                None => Ok(v),
            }
        };
        let v = search()
            .or_else(|first| search().map_err(|second| format!("{first}, then {second}")))?;
        Ok(parse(&v, lang, self.chars))
    }

    #[cfg(feature = "search")]
    fn get(&self, url: &str, params: &[(&str, &str)]) -> Result<String, String> {
        let mut req = self.agent.get(url);
        for (k, v) in params {
            req = req.query(k, v);
        }
        let mut resp = req.call().map_err(|e| e.to_string())?;
        resp.body_mut().read_to_string().map_err(|e| e.to_string())
    }

    #[cfg(not(feature = "search"))]
    fn get(&self, url: &str, _: &[(&str, &str)]) -> Result<String, String> {
        Err(format!(
            "{url}: rli-server was built without --features search"
        ))
    }
}

/// The pages of an API reply, in the search's order (the reply's own order is not), without those
/// with no opening text.
pub fn parse(v: &Value, lang: &str, chars: usize) -> Vec<Page> {
    let mut pages: Vec<&Value> = v["query"]["pages"]
        .as_array()
        .map(|a| a.iter().collect())
        .unwrap_or_default();
    pages.sort_by_key(|p| p["index"].as_u64().unwrap_or(u64::MAX));
    pages
        .into_iter()
        .filter_map(|p| {
            let text = cut(p["extract"].as_str()?.trim(), chars);
            (!text.is_empty()).then(|| Page {
                title: p["title"].as_str().unwrap_or_default().to_string(),
                text,
                link: p["fullurl"].as_str().unwrap_or_default().to_string(),
                lang: lang.to_string(),
                item: p["pageprops"]["wikibase_item"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string(),
                facts: Vec::new(),
            })
        })
        .collect()
}

/// At most `chars` characters, ending at the last full stop in them if that keeps over half.
fn cut(text: &str, chars: usize) -> String {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.chars().count() <= chars {
        return text;
    }
    let head: String = text.chars().take(chars).collect();
    match head.rfind(". ") {
        Some(i) if head[..i].chars().count() > chars / 2 => head[..=i].to_string(),
        _ => format!("{}…", head.trim_end()),
    }
}

const SW_WORDS: &[&str] = &[
    "ni", "na", "ya", "wa", "za", "la", "kwa", "katika", "je", "nini", "gani", "nani", "wapi",
    "lini", "vipi", "ngapi", "mingapi", "ipi", "upi", "yupi", "kuhusu", "eleza", "nieleze", "taja",
    "huu", "hii", "hiyo", "alikuwa", "ilikuwa", "mji", "nchi", "mkuu", "rais",
];
const EN_WORDS: &[&str] = &[
    "the", "is", "are", "was", "of", "what", "who", "where", "when", "which", "how", "and", "in",
    "a", "an", "about", "tell", "me", "did", "does",
];

/// Question and function words, left out of a search.
const QUESTION_WORDS: &[&str] = &[
    "una",
    "ina",
    "iko",
    "uko",
    "liko",
    "yuko",
    "ziko",
    "je",
    "tafadhali",
    "were",
    "do",
    "can",
    "could",
    "you",
    "i",
    "it",
    "this",
    "that",
    "to",
    "on",
    "for",
    "tall",
    "many",
    "much",
    "please",
    "explain",
    "describe",
];

fn is_question_word(w: &str) -> bool {
    let w = w.to_lowercase();
    [SW_WORDS, EN_WORDS, QUESTION_WORDS]
        .iter()
        .any(|l| l.contains(&w.as_str()))
        && !["mji", "nchi", "mkuu", "rais"].contains(&w.as_str())
}

/// What to search for, in turn: the words that aren't question words, then the names among them
/// (capitalised), where those differ. Empty only for a query of question words alone.
pub fn search_terms(query: &str) -> Vec<String> {
    let words: Vec<&str> = query
        .split(|c: char| !(c.is_alphanumeric() || c == '-' || c == '\''))
        .filter(|w| !w.is_empty() && !is_question_word(w))
        .collect();
    let all = words.join(" ");
    let names = words
        .iter()
        .filter(|w| w.chars().next().is_some_and(char::is_uppercase))
        .copied()
        .collect::<Vec<_>>()
        .join(" ");
    let mut tries = vec![all];
    if !names.is_empty() && names != tries[0] {
        tries.push(names);
    }
    tries.retain(|t| !t.is_empty());
    tries
}

/// Words that start the names of Swahili Wikipedia's articles on places and things ("Mlima Meru",
/// "Ziwa Victoria"): a search of a name alone has no function words to tell its language by.
const SW_NAME_WORDS: &[&str] = &[
    "mlima",
    "milima",
    "ziwa",
    "maziwa",
    "mto",
    "mito",
    "bahari",
    "kisiwa",
    "visiwa",
    "mkoa",
    "wilaya",
    "jiji",
    "hifadhi",
    "mbuga",
    "vita",
    "mapinduzi",
    "uhuru",
    "jamhuri",
    "chuo",
    "benki",
    "shule",
    "hospitali",
    "kanisa",
    "msikiti",
    "chama",
    "historia",
    "lugha",
    "mfalme",
    "malkia",
    "waziri",
    "serikali",
    "bunge",
    "kabila",
    "ufalme",
    "dola",
    "rasi",
    "pwani",
];

/// Reads as Swahili: more of its words are common Swahili ones than common English ones.
pub fn swahili(text: &str) -> bool {
    let (mut sw, mut en) = (0, 0);
    for w in text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
    {
        let w = w.to_lowercase();
        sw += (SW_WORDS.contains(&w.as_str()) || SW_NAME_WORDS.contains(&w.as_str())) as usize;
        en += EN_WORDS.contains(&w.as_str()) as usize;
    }
    sw > en
}

/// The user's message with the articles before it, and the instruction to answer from them.
pub fn prompt(question: &str, pages: &[Page]) -> String {
    let sw = swahili(question);
    let mut s = String::from(if sw {
        "Makala za Wikipedia:\n"
    } else {
        "Wikipedia articles:\n"
    });
    for (i, p) in pages.iter().enumerate() {
        s += &format!("{}. {}: {}\n", i + 1, p.title, p.text);
        for f in &p.facts {
            s += &format!("   {f}\n");
        }
    }
    s += if sw {
        "\nJibu kwa kutumia makala hizi. Kama hazisemi, jibu kwamba hujui.\nSwali: "
    } else {
        "\nAnswer using these articles. If they don't say, answer that you don't know.\nQuestion: "
    };
    s += question.trim();
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Value {
        serde_json::from_str(include_str!("../tests/fixtures/wiki_sw_search.json")).unwrap()
    }

    #[test]
    fn parse_keeps_the_search_order_and_the_links() {
        let mut v = fixture();
        v["query"]["pages"].as_array_mut().unwrap().reverse();
        let pages = parse(&v, "sw", 800);
        let titles: Vec<&str> = pages.iter().map(|p| p.title.as_str()).collect();
        assert_eq!(titles, ["Mji mkuu", "Dodoma (mji)", "Mji Mkuu (Morogoro)"]);
        assert_eq!(pages[1].link, "https://sw.wikipedia.org/wiki/Dodoma_(mji)");
        assert!(pages[1].text.contains("ni mji mkuu wa Tanzania"));
        assert_eq!(pages[1].to_json()["source"], "Wikipedia (sw)");
    }

    #[test]
    fn parse_skips_pages_without_an_opening_and_an_empty_reply() {
        let v = json!({"query": {"pages": [{"title": "A", "index": 1, "extract": "  "},
            {"title": "B", "index": 2, "extract": "B is a letter.", "fullurl": "https://x"}]}});
        let pages = parse(&v, "en", 800);
        assert_eq!(pages.len(), 1);
        assert_eq!(pages[0].title, "B");
        assert!(parse(&json!({"batchcomplete": true}), "en", 800).is_empty());
    }

    #[test]
    fn cut_ends_at_a_sentence_and_joins_lines() {
        assert_eq!(cut("One.\nTwo  words.", 100), "One. Two words.");
        let text = "Dodoma is the capital. It is in the centre of the country. It grew fast.";
        assert_eq!(cut(text, 40), "Dodoma is the capital.");
        assert_eq!(
            cut(text, 50),
            "Dodoma is the capital. It is in the centre of the…"
        );
        assert_eq!(
            cut("A long sentence without any stop at all", 10),
            "A long sen…"
        );
    }

    #[test]
    fn search_terms_drop_question_words_then_keep_the_names() {
        // A sentence's first word counts as a name: a second try only if the first finds nothing.
        assert_eq!(
            search_terms("Mji mkuu wa Tanzania ni upi?"),
            ["Mji mkuu Tanzania", "Mji Tanzania"]
        );
        assert_eq!(
            search_terms("Mlima Meru una urefu gani?"),
            ["Mlima Meru urefu", "Mlima Meru"]
        );
        assert_eq!(
            search_terms("When did the Zanzibar Revolution happen?"),
            ["Zanzibar Revolution happen", "Zanzibar Revolution"]
        );
        assert_eq!(search_terms("How tall is Mount Meru?"), ["Mount Meru"]);
        assert_eq!(search_terms("Julius Nyerere"), ["Julius Nyerere"]);
        assert!(search_terms("What is it?").is_empty());
    }

    #[test]
    fn swahili_tells_the_question_language() {
        assert!(swahili("Mji mkuu wa Tanzania ni upi?"));
        assert!(swahili("Nieleze kuhusu Julius Nyerere"));
        assert!(!swahili("What is the capital of Tanzania?"));
        assert!(!swahili("Julius Nyerere"));
        assert!(swahili("Mlima Meru"));
        assert!(swahili("Vita vya Maji Maji"));
        assert!(!swahili("Mount Meru"));
        assert!(!swahili("Lake Victoria"));
    }

    #[test]
    fn prompt_puts_the_articles_before_the_question_in_its_language() {
        let pages = parse(&fixture(), "sw", 120);
        let p = prompt("Mji mkuu wa Tanzania ni upi?", &pages);
        assert!(p.starts_with("Makala za Wikipedia:\n1. Mji mkuu: "));
        assert!(p.ends_with("Swali: Mji mkuu wa Tanzania ni upi?"));
        let p = prompt("What is the capital of Tanzania?", &pages[1..2]);
        assert!(p.starts_with("Wikipedia articles:\n1. Dodoma (mji): "));
        assert!(p.ends_with("Question: What is the capital of Tanzania?"));
    }
}
