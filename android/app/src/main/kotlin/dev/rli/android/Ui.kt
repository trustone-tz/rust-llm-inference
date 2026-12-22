package dev.rli.android

import android.app.Activity
import android.content.Context
import android.content.res.ColorStateList
import android.graphics.Typeface
import android.graphics.drawable.Drawable
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.RippleDrawable
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.view.WindowInsets
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.LinearLayout
import android.widget.TextView

// Plain-view helpers the screens share.

fun Context.dp(v: Int) = (v * resources.displayMetrics.density).toInt()

fun Context.color(id: Int) = getColor(id)

fun Context.rounded(fill: Int, radiusDp: Int) = GradientDrawable().apply {
    setColor(fill)
    cornerRadius = dp(radiusDp).toFloat()
}

/** [shape] with the system's touch feedback drawn over it, clipped to it. */
fun Context.ripple(shape: Drawable) = RippleDrawable(ColorStateList.valueOf(color(R.color.divider)), shape, null)

fun Context.divider() = View(this).apply {
    setBackgroundColor(color(R.color.divider))
    layoutParams = LinearLayout.LayoutParams(MATCH_PARENT, 1)
}

/** A 48dp round icon button, tinted [tint]. */
fun Context.iconButton(icon: Int, description: String, tint: Int = R.color.text, onClick: () -> Unit) =
    ImageButton(this).apply {
        setImageResource(icon)
        setColorFilter(color(tint))
        contentDescription = description
        background = RippleDrawable(
            ColorStateList.valueOf(color(R.color.divider)), null,
            GradientDrawable().apply { shape = GradientDrawable.OVAL; setColor(0xFFFFFFFF.toInt()) },
        )
        setOnClickListener { onClick() }
    }

/** A header row: [start] views, then a flexible gap, then [end] views. */
fun Context.headerRow(start: List<View>, end: List<View>) = LinearLayout(this).apply {
    orientation = LinearLayout.HORIZONTAL
    gravity = Gravity.CENTER_VERTICAL
    setBackgroundColor(color(R.color.bg))
    start.forEach { addView(it) }
    addView(View(context), LinearLayout.LayoutParams(0, 0, 1f))
    end.forEach { addView(it) }
}

/** A sub-screen's header: back, then [title], then [end]. */
fun Activity.subHeader(title: String, end: List<View> = emptyList()): LinearLayout {
    val name = TextView(this).apply {
        text = title
        textSize = 20f
        setTypeface(null, Typeface.BOLD)
        setTextColor(color(R.color.text))
        setPadding(dp(4), 0, 0, 0)
    }
    return headerRow(listOf(iconButton(R.drawable.ic_back, "Back") { finish() }, name), end).apply {
        children().forEach { if (it is ImageButton) it.layoutParams = LinearLayout.LayoutParams(dp(48), dp(48)) }
    }
}

private fun LinearLayout.children() = (0 until childCount).map { getChildAt(it) }

/**
 * Sets [header], a divider, [body] (taking the rest) and [footer] as the content, padded clear of
 * the system bars and the keyboard: from Android 15 an app draws edge to edge. [overlay], if
 * given, is laid over all of it.
 */
fun Activity.setScreen(
    header: View,
    body: View,
    footer: View? = null,
    overlay: View? = null,
    onKeyboard: () -> Unit = {},
) {
    val root = LinearLayout(this).apply {
        orientation = LinearLayout.VERTICAL
        setBackgroundColor(color(R.color.bg))
        addView(header, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
        addView(divider())
        addView(body, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f))
        if (footer != null) {
            addView(divider())
            addView(footer, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
        }
    }
    val headerPad = intArrayOf(header.paddingLeft, header.paddingTop, header.paddingRight, header.paddingBottom)
    val last = footer ?: body
    val lastPad = intArrayOf(last.paddingLeft, last.paddingTop, last.paddingRight, last.paddingBottom)
    root.setOnApplyWindowInsetsListener { _, insets ->
        val bars = insets.getInsets(WindowInsets.Type.systemBars())
        val ime = insets.getInsets(WindowInsets.Type.ime())
        header.setPadding(headerPad[0] + bars.left, headerPad[1] + bars.top, headerPad[2] + bars.right, headerPad[3])
        last.setPadding(
            lastPad[0] + bars.left, lastPad[1], lastPad[2] + bars.right,
            lastPad[3] + maxOf(bars.bottom, ime.bottom),
        )
        if (ime.bottom > 0) onKeyboard()
        WindowInsets.CONSUMED
    }
    if (overlay == null) {
        setContentView(root)
        return
    }
    setContentView(FrameLayout(this).apply {
        addView(root, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
        addView(overlay, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
    })
}
