//! `--weather-tool`: the weather in a town from Open-Meteo, for the chat page's `get_weather` tool.
//! Its free API needs no key and is for non-commercial use, 10000 requests a day.

use serde_json::{Value, json};
#[cfg(feature = "search")]
use std::time::Duration;

pub const OPEN_METEO: [&str; 2] = [
    "https://geocoding-api.open-meteo.com/v1/search",
    "https://api.open-meteo.com/v1/forecast",
];
#[cfg(feature = "search")]
const TIMEOUT: Duration = Duration::from_secs(5);
/// A town's name, not a pasted page.
const MAX_CITY_CHARS: usize = 80;

pub struct Weather {
    /// Finds a town's coordinates, and gives the forecast for them.
    urls: [String; 2],
    /// The town of a call that names none (`--weather-city`).
    city: String,
    #[cfg(feature = "search")]
    agent: ureq::Agent,
}

impl Weather {
    #[cfg(feature = "search")]
    pub fn new(urls: [String; 2], city: String) -> Result<Self, String> {
        let config = ureq::Agent::config_builder()
            .timeout_global(Some(TIMEOUT))
            .build();
        Ok(Self {
            urls,
            city,
            agent: config.into(),
        })
    }

    #[cfg(not(feature = "search"))]
    pub fn new(_: [String; 2], _: String) -> Result<Self, String> {
        Err("--weather-tool needs rli-server built with --features search".into())
    }

    /// The weather in `city`, else in the default town. `None`: there is no such place.
    pub fn find(&self, city: Option<&str>) -> Result<Option<Value>, String> {
        let city = city.map(str::trim).filter(|c| !c.is_empty());
        let name: String = city
            .unwrap_or(&self.city)
            .chars()
            .take(MAX_CITY_CHARS)
            .collect();
        let found = self.get(&self.urls[0], &[("name", name), ("count", "1".into())])?;
        let Some(place) = found["results"].get(0) else {
            return Ok(None);
        };
        let (Some(lat), Some(lon)) = (place["latitude"].as_f64(), place["longitude"].as_f64())
        else {
            return Err("a place without coordinates".into());
        };
        let forecast = self.get(
            &self.urls[1],
            &[
                ("latitude", lat.to_string()),
                ("longitude", lon.to_string()),
                ("current", "temperature_2m,weather_code".into()),
                (
                    "daily",
                    "temperature_2m_min,temperature_2m_max,precipitation_probability_max".into(),
                ),
                ("timezone", "auto".into()),
                ("forecast_days", "2".into()),
            ],
        )?;
        summary(place, &forecast).map(Some)
    }

    #[cfg(feature = "search")]
    fn get(&self, url: &str, params: &[(&str, String)]) -> Result<Value, String> {
        let mut req = self.agent.get(url);
        for (k, v) in params {
            req = req.query(k, v);
        }
        let mut resp = req.call().map_err(|e| e.to_string())?;
        let text = resp
            .body_mut()
            .read_to_string()
            .map_err(|e| e.to_string())?;
        serde_json::from_str(&text).map_err(|e| e.to_string())
    }

    #[cfg(not(feature = "search"))]
    fn get(&self, _: &str, _: &[(&str, String)]) -> Result<Value, String> {
        Err("rli-server was built without --features search".into())
    }
}

/// What the page needs of both answers: whole degrees Celsius, today and tomorrow, and the WMO code of
/// the sky now.
fn summary(place: &Value, forecast: &Value) -> Result<Value, String> {
    let round = |v: &Value| v.as_f64().map(|t| t.round() as i64);
    let (now, daily) = (&forecast["current"], &forecast["daily"]);
    let day = |i: usize| {
        Some(json!({
            "min": round(&daily["temperature_2m_min"][i])?,
            "max": round(&daily["temperature_2m_max"][i])?,
            // Missing where the model behind the forecast has none.
            "rain": round(&daily["precipitation_probability_max"][i]),
        }))
    };
    let parts = (
        round(&now["temperature_2m"]),
        now["weather_code"].as_u64(),
        day(0),
        day(1),
    );
    let (Some(temperature), Some(code), Some(today), Some(tomorrow)) = parts else {
        return Err("a forecast without temperatures".into());
    };
    Ok(
        json!({"city": place["name"], "country": place["country"], "now": temperature,
        "code": code, "today": today, "tomorrow": tomorrow}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_rounds_temperatures_and_allows_no_rain_chance() {
        let place = json!({"name": "Dodoma", "country": "Tanzania"});
        let mut forecast = json!({
            "current": {"temperature_2m": 20.9, "weather_code": 3},
            "daily": {"temperature_2m_min": [19.6, 19.4], "temperature_2m_max": [29.3, 27.2],
                "precipitation_probability_max": [95, null]}});
        assert_eq!(
            summary(&place, &forecast).unwrap(),
            json!({"city": "Dodoma", "country": "Tanzania", "now": 21, "code": 3,
                "today": {"min": 20, "max": 29, "rain": 95},
                "tomorrow": {"min": 19, "max": 27, "rain": null}})
        );
        forecast["daily"]["temperature_2m_max"] = json!([29.3]);
        assert!(summary(&place, &forecast).is_err());
    }
}
