package dev.rli.android

import android.app.Activity
import android.app.UiModeManager
import android.content.res.ColorStateList
import android.graphics.Typeface
import android.os.Bundle
import android.text.Editable
import android.text.SpannableString
import android.text.style.ForegroundColorSpan
import android.text.style.RelativeSizeSpan
import android.text.TextWatcher
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.RadioButton
import android.widget.RadioGroup
import android.widget.ScrollView
import android.widget.TextView

/** Reply style, length, system prompt and theme. Each change is saved as it is made. */
class SettingsActivity : Activity() {
    private lateinit var settings: Settings
    private lateinit var column: LinearLayout

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        settings = Settings(this)
        column = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(20), dp(8), dp(20), dp(24))
        }

        section("Reply style")
        choices(Settings.Style.entries.map { it.label to it.detail }, settings.style.ordinal) {
            settings.style = Settings.Style.entries[it]
        }

        section("Repetition", "Novaki can repeat itself; a penalty makes that less likely.")
        choices(Settings.Repetition.entries.map { it.label to it.detail }, settings.repetition.ordinal) {
            settings.repetition = Settings.Repetition.entries[it]
        }

        section("Longest reply", "A reply stops here. About 0.75 words a token.")
        choices(Settings.LENGTHS.map { "$it tokens" to null }, Settings.LENGTHS.indexOf(settings.maxTokens).coerceAtLeast(0)) {
            settings.maxTokens = Settings.LENGTHS[it]
        }

        section("System prompt", "Sent before every chat, to steer Novaki. Applies from the next message.")
        column.addView(EditText(this).apply {
            setText(settings.systemPrompt)
            hint = "For example: Answer briefly, in Swahili."
            textSize = 15f
            setTextColor(color(R.color.text))
            setHintTextColor(color(R.color.text_muted))
            background = rounded(color(R.color.surface), 12)
            setPadding(dp(14), dp(12), dp(14), dp(12))
            minLines = 3
            maxLines = 8
            gravity = android.view.Gravity.TOP
            addTextChangedListener(object : TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
                override fun onTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
                override fun afterTextChanged(s: Editable?) { settings.systemPrompt = s.toString() }
            })
        }, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { topMargin = dp(8) })

        section("Theme")
        val modes = listOf(UiModeManager.MODE_NIGHT_AUTO, UiModeManager.MODE_NIGHT_NO, UiModeManager.MODE_NIGHT_YES)
        choices(listOf("Follow the phone" to null, "Light" to null, "Dark" to null), modes.indexOf(settings.theme).coerceAtLeast(0)) {
            settings.theme = modes[it]
            // Saved by the system for this app, which recreates its screens in the new theme.
            getSystemService(UiModeManager::class.java).setApplicationNightMode(modes[it])
        }

        val header = subHeader("Settings").apply { setPadding(dp(4), dp(8), dp(12), dp(8)) }
        setScreen(header, ScrollView(this).apply { addView(column) })
    }

    private fun section(title: String, detail: String? = null) {
        column.addView(TextView(this).apply {
            text = title
            textSize = 14f
            setTypeface(null, Typeface.BOLD)
            setTextColor(color(R.color.accent))
            setPadding(0, dp(20), 0, 0)
        })
        if (detail != null) column.addView(TextView(this).apply {
            text = detail
            textSize = 13f
            setTextColor(color(R.color.text_muted))
            setPadding(0, dp(2), 0, 0)
        })
    }

    /** Radio buttons for [options] (label, detail), [selected] checked; [onPick] gets the index. */
    private fun choices(options: List<Pair<String, String?>>, selected: Int, onPick: (Int) -> Unit) {
        val group = RadioGroup(this)
        options.forEachIndexed { i, (label, detail) ->
            group.addView(RadioButton(this).apply {
                id = View.generateViewId()
                text = if (detail == null) label else SpannableString("$label\n$detail").apply {
                    val start = label.length + 1
                    setSpan(ForegroundColorSpan(color(R.color.text_muted)), start, length, 0)
                    setSpan(RelativeSizeSpan(0.87f), start, length, 0)
                }
                textSize = 15f
                setTextColor(color(R.color.text))
                buttonTintList = ColorStateList.valueOf(color(R.color.accent))
                setPadding(dp(8), dp(10), 0, dp(10))
                isChecked = i == selected
                setOnClickListener { onPick(i) }
            }, RadioGroup.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
        }
        column.addView(group)
    }
}
