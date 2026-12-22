package dev.rli.android

import android.app.UiModeManager
import android.content.Context

/** The user's settings, kept in the app's preferences. */
class Settings(context: Context) {
    private val prefs = context.getSharedPreferences("settings", Context.MODE_PRIVATE)

    var style: Style
        get() = Style.entries.getOrElse(prefs.getInt("style", 0)) { Style.PRECISE }
        set(v) = prefs.edit().putInt("style", v.ordinal).apply()

    var repetition: Repetition
        get() = Repetition.entries.getOrElse(prefs.getInt("repetition", 0)) { Repetition.OFF }
        set(v) = prefs.edit().putInt("repetition", v.ordinal).apply()

    var maxTokens: Int
        get() = prefs.getInt("max_tokens", 1024)
        set(v) = prefs.edit().putInt("max_tokens", v).apply()

    var systemPrompt: String
        get() = prefs.getString("system_prompt", "").orEmpty()
        set(v) = prefs.edit().putString("system_prompt", v).apply()

    /** A [UiModeManager] night mode: MODE_NIGHT_AUTO (follow the phone), _NO or _YES. */
    var theme: Int
        get() = prefs.getInt("theme", UiModeManager.MODE_NIGHT_AUTO)
        set(v) = prefs.edit().putInt("theme", v).apply()

    fun options() = Engine.Options(style.temperature, maxTokens, repetition.penalty)

    enum class Style(val label: String, val detail: String, val temperature: Double) {
        PRECISE("Precise", "The same, most likely answer every time", 0.0),
        BALANCED("Balanced", "A little variety", 0.5),
        CREATIVE("Creative", "More varied, and more often wrong", 0.9),
    }

    enum class Repetition(val label: String, val detail: String, val penalty: Double) {
        OFF("Off", "The model as it is", 1.0),
        LIGHT("Light", "Discourages repeating the last words", 1.05),
        STRONG("Strong", "Discourages it more; can make replies odd", 1.15),
    }

    companion object {
        val LENGTHS = listOf(256, 512, 1024, 2048)
    }
}
