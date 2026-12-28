//! Exact facts for the top Wikipedia article, from Wikidata: heights, populations, dates, places,
//! offices. A fixed list of properties, named here in English and Swahili; the things a statement
//! points to (a country, an office) are named in the reader's language, else in English. Wikidata
//! gets the article's item id (such as Q309098), never the user's words.

use serde_json::Value;
use std::collections::HashMap;

/// Wikidata's API.
pub const WIKIDATA: &str = "https://www.wikidata.org/w/api.php";
/// At most this many facts an article: they go into the prompt.
const MAX_FACTS: usize = 10;
/// At most this many values a property (offices held, occupations).
const MAX_VALUES: usize = 3;

/// The properties used, in the order shown: id, English name, Swahili name.
const PROPS: &[(&str, &str, &str)] = &[
    ("P31", "Is a", "Ni"),
    ("P569", "Born", "Alizaliwa"),
    ("P19", "Place of birth", "Mahali alipozaliwa"),
    ("P570", "Died", "Alifariki"),
    ("P20", "Place of death", "Mahali alipofariki"),
    ("P39", "Position held", "Nafasi aliyoshika"),
    ("P106", "Occupation", "Kazi"),
    ("P27", "Citizenship", "Uraia"),
    ("P17", "Country", "Nchi"),
    ("P131", "Located in", "Iko katika"),
    ("P36", "Capital", "Mji mkuu"),
    ("P1376", "Capital of", "Mji mkuu wa"),
    ("P2044", "Elevation", "Mwinuko"),
    ("P2048", "Height", "Urefu"),
    ("P2043", "Length", "Urefu"),
    ("P2046", "Area", "Eneo"),
    ("P1082", "Population", "Idadi ya watu"),
    ("P35", "Head of state", "Mkuu wa nchi"),
    ("P6", "Head of government", "Mkuu wa serikali"),
    ("P37", "Official language", "Lugha rasmi"),
    ("P38", "Currency", "Sarafu"),
    ("P112", "Founded by", "Mwanzilishi"),
    ("P159", "Headquarters", "Makao makuu"),
    ("P571", "Founded", "Ilianzishwa"),
    ("P576", "Dissolved", "Ilivunjwa"),
    ("P585", "Date", "Tarehe"),
    ("P580", "Began", "Ilianza"),
    ("P582", "Ended", "Iliisha"),
];

/// Units by item: English, Swahili. A quantity in another unit is left out rather than misread.
const UNITS: &[(&str, &str, &str)] = &[
    ("Q11573", "m", "mita"),
    ("Q828224", "km", "kilomita"),
    ("Q712226", "km²", "kilomita za mraba"),
    ("Q35852", "ha", "hekta"),
];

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

/// The statements of a property to show: the preferred ones if any, else the normal ones; never
/// deprecated. A property with dated values (population) keeps the latest only.
fn statements<'a>(claims: &'a Value, prop: &str) -> Vec<&'a Value> {
    let all: Vec<&Value> = claims[prop]
        .as_array()
        .map(|a| a.iter().collect())
        .unwrap_or_default();
    let preferred: Vec<&Value> = all
        .iter()
        .copied()
        .filter(|c| c["rank"] == "preferred")
        .collect();
    let mut chosen = if preferred.is_empty() {
        all.into_iter().filter(|c| c["rank"] == "normal").collect()
    } else {
        preferred
    };
    let date = |c: &Value| {
        c["qualifiers"]["P585"][0]["datavalue"]["value"]["time"]
            .as_str()
            .map(str::to_owned)
    };
    if chosen.len() > 1 && chosen.iter().all(|c| date(c).is_some()) {
        chosen.sort_by_key(|c| std::cmp::Reverse(date(c)));
        chosen.truncate(1);
    }
    chosen
}

/// The items an entity's statements point to, whose names [`facts`] needs.
pub fn value_items(entity: &Value) -> Vec<String> {
    let mut ids = Vec::new();
    for (prop, _, _) in PROPS {
        for c in statements(&entity["claims"], prop)
            .into_iter()
            .take(MAX_VALUES)
        {
            if let Some(id) = c["mainsnak"]["datavalue"]["value"]["id"].as_str()
                && !ids.iter().any(|i| i == id)
            {
                ids.push(id.to_string());
            }
        }
    }
    ids
}

/// Item names from a `wbgetentities` reply with `props=labels`: Swahili where asked and given,
/// else English.
pub fn labels(reply: &Value, sw: bool) -> HashMap<String, String> {
    let mut out = HashMap::new();
    if let Some(entities) = reply["entities"].as_object() {
        for (id, e) in entities {
            let l = &e["labels"];
            let name =
                if sw { l["sw"]["value"].as_str() } else { None }.or(l["en"]["value"].as_str());
            if let Some(name) = name {
                out.insert(id.clone(), name.to_string());
            }
        }
    }
    out
}

/// "Name: value, value" lines for an entity, in [`PROPS`]'s order, in the reader's language.
pub fn facts(entity: &Value, names: &HashMap<String, String>, sw: bool) -> Vec<String> {
    let mut out = Vec::new();
    for (prop, en, swn) in PROPS {
        let values: Vec<String> = statements(&entity["claims"], prop)
            .into_iter()
            .filter_map(|c| value(c, names, sw))
            .take(MAX_VALUES)
            .collect();
        if !values.is_empty() {
            out.push(format!(
                "{}: {}",
                if sw { swn } else { en },
                values.join(", ")
            ));
        }
        if out.len() == MAX_FACTS {
            break;
        }
    }
    out
}

/// One statement's value as text, with the years it held for an office or a period.
fn value(c: &Value, names: &HashMap<String, String>, sw: bool) -> Option<String> {
    let v = &c["mainsnak"]["datavalue"]["value"];
    let text = match c["mainsnak"]["datatype"].as_str()? {
        "wikibase-item" => names.get(v["id"].as_str()?)?.clone(),
        "quantity" => quantity(v, sw)?,
        "time" => time(v, sw)?,
        _ => return None,
    };
    let year = |q: &str| {
        let t = c["qualifiers"][q][0]["datavalue"]["value"]["time"].as_str()?;
        t.get(1..5)
            .filter(|y| y.chars().all(|d| d.is_ascii_digit()))
            .map(str::to_owned)
    };
    Some(match (year("P580"), year("P582")) {
        (Some(a), Some(b)) => format!("{text} ({a}–{b})"),
        (Some(a), None) => format!("{text} ({} {a})", if sw { "tangu" } else { "from" }),
        _ => text,
    })
}

fn quantity(v: &Value, sw: bool) -> Option<String> {
    let amount = v["amount"].as_str()?.trim_start_matches('+');
    let number = grouped(amount)?;
    let unit = v["unit"].as_str()?;
    if unit == "1" {
        return Some(number);
    }
    let id = unit.rsplit('/').next()?;
    let &(_, en, swu) = UNITS.iter().find(|(u, _, _)| *u == id)?;
    Some(if sw {
        format!("{swu} {number}")
    } else {
        format!("{number} {en}")
    })
}

/// "4562.13" as "4,562.13"; None for what isn't a plain decimal.
fn grouped(amount: &str) -> Option<String> {
    let (whole, frac) = amount.split_once('.').unwrap_or((amount, ""));
    let negative = whole.starts_with('-');
    let digits = whole.trim_start_matches('-');
    if digits.is_empty()
        || !digits.chars().all(|c| c.is_ascii_digit())
        || !frac.chars().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let mut s = String::new();
    for (i, d) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            s.push(',');
        }
        s.push(d);
    }
    let sign = if negative { "-" } else { "" };
    Some(if frac.is_empty() {
        format!("{sign}{s}")
    } else {
        format!("{sign}{s}.{frac}")
    })
}

/// A date to its precision: a year (9), a month (10) or a day (11). Before year 1 is left out.
fn time(v: &Value, sw: bool) -> Option<String> {
    let t = v["time"].as_str()?.strip_prefix('+')?;
    let (year, rest) = t.split_once('-')?;
    let year: u32 = year.parse().ok()?;
    let month: usize = rest.get(..2)?.parse().ok()?;
    let day: u32 = rest.get(3..5)?.parse().ok()?;
    let months = if sw { &MIEZI } else { &MONTHS };
    match v["precision"].as_u64()? {
        9 => Some(year.to_string()),
        10 if (1..=12).contains(&month) => Some(format!("{} {year}", months[month - 1])),
        11 if (1..=12).contains(&month) && day > 0 => {
            Some(format!("{day} {} {year}", months[month - 1]))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn entity(id: &str) -> Value {
        let v: Value =
            serde_json::from_str(include_str!("../tests/fixtures/wikidata_claims.json")).unwrap();
        v["entities"][id].clone()
    }

    fn names(sw: bool) -> HashMap<String, String> {
        labels(
            &serde_json::from_str(include_str!("../tests/fixtures/wikidata_labels.json")).unwrap(),
            sw,
        )
    }

    #[test]
    fn a_mountain_has_its_country_and_exact_elevation_in_both_languages() {
        let meru = entity("Q309098");
        let en = facts(&meru, &names(false), false);
        assert!(en.contains(&"Country: Tanzania".to_string()), "{en:?}");
        assert!(en.contains(&"Elevation: 4,562.13 m".to_string()), "{en:?}");
        let sw = facts(&meru, &names(true), true);
        assert!(sw.contains(&"Mwinuko: mita 4,562.13".to_string()), "{sw:?}");
        assert!(
            sw.iter()
                .any(|f| f.starts_with("Ni: ") && f.contains("mlima")),
            "{sw:?}"
        );
    }

    #[test]
    fn a_person_has_dates_places_and_offices_with_years() {
        let nyerere = entity("Q186525");
        let en = facts(&nyerere, &names(false), false);
        assert!(en.contains(&"Born: 13 April 1922".to_string()), "{en:?}");
        assert!(en.contains(&"Died: 14 October 1999".to_string()), "{en:?}");
        assert!(
            en.contains(&"Place of birth: Butiama".to_string()),
            "{en:?}"
        );
        assert!(
            en.iter()
                .any(|f| f.starts_with("Position held: President of Tanzania (1964–1985)")),
            "{en:?}"
        );
        let sw = facts(&nyerere, &names(true), true);
        assert!(
            sw.contains(&"Alizaliwa: 13 Aprili 1922".to_string()),
            "{sw:?}"
        );
        // No Swahili name: the English one.
        assert!(
            sw.iter().any(|f| f.contains("President of Tanzania")),
            "{sw:?}"
        );
        assert!(en.len() <= MAX_FACTS);
    }

    #[test]
    fn a_city_keeps_its_latest_population_only() {
        let dodoma = entity("Q3866");
        let en = facts(&dodoma, &names(false), false);
        let pop: Vec<&String> = en
            .iter()
            .filter(|f| f.starts_with("Population: "))
            .collect();
        assert_eq!(pop.len(), 1, "{en:?}");
        assert!(!pop[0].contains(", "), "{pop:?}");
        assert!(en.contains(&"Founded: 1906".to_string()), "{en:?}");
    }

    #[test]
    fn value_items_lists_each_item_once() {
        let ids = value_items(&entity("Q186525"));
        assert!(ids.contains(&"Q924".to_string()));
        let mut sorted = ids.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), ids.len());
    }

    #[test]
    fn values_are_formatted_or_left_out() {
        assert_eq!(grouped("213636").as_deref(), Some("213,636"));
        assert_eq!(grouped("1120").as_deref(), Some("1,120"));
        assert_eq!(grouped("12").as_deref(), Some("12"));
        assert_eq!(grouped("1e5"), None);
        let q = |unit: &str| quantity(&json!({"amount": "+2576", "unit": unit}), false);
        assert_eq!(
            q("http://www.wikidata.org/entity/Q712226").as_deref(),
            Some("2,576 km²")
        );
        assert_eq!(
            q("http://www.wikidata.org/entity/Q3710"),
            None,
            "an unknown unit"
        );
        let t = |time: &str, precision: u64| {
            self::time(&json!({"time": time, "precision": precision}), true)
        };
        assert_eq!(
            t("+1964-01-12T00:00:00Z", 11).as_deref(),
            Some("12 Januari 1964")
        );
        assert_eq!(
            t("+1964-01-00T00:00:00Z", 10).as_deref(),
            Some("Januari 1964")
        );
        assert_eq!(t("+1906-00-00T00:00:00Z", 9).as_deref(), Some("1906"));
        assert_eq!(t("-0500-00-00T00:00:00Z", 9), None);
    }

    #[test]
    fn deprecated_statements_are_never_shown() {
        let e = json!({"claims": {"P2044": [
            {"rank": "deprecated", "mainsnak": {"datatype": "quantity", "datavalue": {"value": {"amount": "+1", "unit": "1"}}}},
            {"rank": "normal", "mainsnak": {"datatype": "quantity", "datavalue": {"value": {"amount": "+2", "unit": "1"}}}}]}});
        assert_eq!(facts(&e, &HashMap::new(), false), ["Elevation: 2"]);
    }
}
