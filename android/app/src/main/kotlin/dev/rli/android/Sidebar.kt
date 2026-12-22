package dev.rli.android

import android.app.Activity
import android.app.AlertDialog
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.graphics.drawable.InsetDrawable
import android.os.Build
import android.text.TextUtils
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.view.WindowInsets
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.window.OnBackInvokedCallback
import android.window.OnBackInvokedDispatcher

/**
 * The saved chats in a panel that slides in from the left over the chat, with New chat at its
 * top and Settings at its foot. Plain views: the platform's drawer is AndroidX's.
 */
class Sidebar(
    private val activity: Activity,
    private val store: Store,
    private val current: () -> Long?,
    private val onOpen: (Long) -> Unit,
    private val onNew: () -> Unit,
    private val onSettings: () -> Unit,
    private val onDeleted: (Long?) -> Unit,
) {
    var isOpen = false
        private set

    private val panelWidth = minOf(activity.dp(304), (activity.resources.displayMetrics.widthPixels * 0.84).toInt())
    private val list = LinearLayout(activity).apply { orientation = LinearLayout.VERTICAL }
    private val deleteAll: TextView
    private val scrim = View(activity).apply {
        setBackgroundColor(0x66000000)
        alpha = 0f
        setOnClickListener { close() }
    }
    private val panel: LinearLayout
    private val back = OnBackInvokedCallback { close() }

    /** The overlay to lay over the screen: scrim and panel, hidden until [open]. */
    val view: FrameLayout

    init {
        val a = activity
        val logo = ImageView(a).apply {
            setImageResource(R.drawable.novaki_wordmark)
            contentDescription = "Novaki"
            setPadding(a.dp(20), a.dp(16), 0, a.dp(12))
        }
        deleteAll = row(R.drawable.ic_delete, "Delete all chats", R.color.error) {
            confirm("Delete all chats?", "Every saved chat is removed from this phone.") {
                store.deleteAll()
                onDeleted(null)
                fill()
            }
        }
        panel = LinearLayout(a).apply {
            orientation = LinearLayout.VERTICAL
            // A line down its right edge: on a dark theme the shadow doesn't show.
            val fill = GradientDrawable().apply {
                setColor(a.color(R.color.bg))
                setStroke(1, a.color(R.color.divider))
            }
            background = InsetDrawable(fill, -1, -1, 0, -1)
            elevation = a.dp(8).toFloat()
            isClickable = true
            addView(logo, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT))
            addView(row(R.drawable.ic_new_chat, "New chat") { onNew(); close() })
            addView(label("Chats"))
            addView(ScrollView(a).apply { addView(list) }, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f))
            addView(a.divider())
            addView(deleteAll)
            addView(row(R.drawable.ic_settings, "Settings") { close(); onSettings() })
            translationX = -panelWidth.toFloat()
            setOnApplyWindowInsetsListener { v, insets ->
                val bars = insets.getInsets(WindowInsets.Type.systemBars())
                v.setPadding(bars.left, bars.top, 0, bars.bottom + a.dp(8))
                insets
            }
        }
        view = FrameLayout(a).apply {
            visibility = View.GONE
            addView(scrim, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
            addView(panel, FrameLayout.LayoutParams(panelWidth, MATCH_PARENT))
        }
    }

    fun open() {
        if (isOpen) return
        isOpen = true
        fill()
        view.visibility = View.VISIBLE
        panel.animate().translationX(0f).setDuration(DURATION).start()
        scrim.animate().alpha(1f).setDuration(DURATION).start()
        if (Build.VERSION.SDK_INT >= 33) {
            activity.onBackInvokedDispatcher.registerOnBackInvokedCallback(OnBackInvokedDispatcher.PRIORITY_DEFAULT, back)
        }
    }

    fun close() {
        if (!isOpen) return
        isOpen = false
        if (Build.VERSION.SDK_INT >= 33) activity.onBackInvokedDispatcher.unregisterOnBackInvokedCallback(back)
        scrim.animate().alpha(0f).setDuration(DURATION).start()
        panel.animate().translationX(-panelWidth.toFloat()).setDuration(DURATION)
            .withEndAction { if (!isOpen) view.visibility = View.GONE }.start()
    }

    private fun fill() {
        val a = activity
        list.removeAllViews()
        val chats = store.chats()
        deleteAll.visibility = if (chats.isEmpty()) View.GONE else View.VISIBLE
        if (chats.isEmpty()) {
            list.addView(TextView(a).apply {
                text = "Your chats will appear here."
                textSize = 14f
                setTextColor(a.color(R.color.text_muted))
                setPadding(a.dp(20), a.dp(8), a.dp(20), 0)
            })
            return
        }
        val open = current()
        for (chat in chats) list.addView(chatRow(chat, chat.id == open))
    }

    private fun chatRow(chat: ChatRow, selected: Boolean): LinearLayout {
        val a = activity
        val title = TextView(a).apply {
            text = chat.title
            textSize = 15f
            setTextColor(a.color(R.color.text))
            if (selected) setTypeface(null, Typeface.BOLD)
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        val delete = a.iconButton(R.drawable.ic_delete, "Delete chat", R.color.text_muted) {
            confirm("Delete this chat?", chat.title) {
                store.delete(chat.id)
                onDeleted(chat.id)
                fill()
            }
        }
        return LinearLayout(a).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(a.dp(12), 0, a.dp(4), 0)
            background = a.ripple(a.rounded(a.color(if (selected) R.color.surface else R.color.bg), 12))
            addView(title, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            addView(delete, LinearLayout.LayoutParams(a.dp(40), a.dp(40)))
            setOnClickListener { onOpen(chat.id); close() }
            layoutParams = LinearLayout.LayoutParams(MATCH_PARENT, a.dp(48)).apply {
                marginStart = a.dp(8)
                marginEnd = a.dp(8)
            }
        }
    }

    /** A full-width row of an icon and [text]. */
    private fun row(icon: Int, text: String, tint: Int = R.color.text, onClick: () -> Unit): TextView {
        val a = activity
        return TextView(a).apply {
            this.text = text
            textSize = 15f
            setTextColor(a.color(tint))
            gravity = Gravity.CENTER_VERTICAL
            val d = a.getDrawable(icon)!!.mutate().apply { setTint(a.color(tint)) }
            setCompoundDrawablesRelativeWithIntrinsicBounds(d, null, null, null)
            compoundDrawablePadding = a.dp(14)
            setPadding(a.dp(20), 0, a.dp(20), 0)
            background = a.ripple(a.rounded(a.color(R.color.bg), 0))
            setOnClickListener { onClick() }
            layoutParams = LinearLayout.LayoutParams(MATCH_PARENT, a.dp(52))
        }
    }

    private fun label(text: String) = TextView(activity).apply {
        this.text = text
        textSize = 13f
        setTypeface(null, Typeface.BOLD)
        setTextColor(activity.color(R.color.text_muted))
        setPadding(activity.dp(20), activity.dp(12), 0, activity.dp(6))
    }

    private fun confirm(title: String, message: String, onYes: () -> Unit) {
        AlertDialog.Builder(activity)
            .setTitle(title)
            .setMessage(message)
            .setPositiveButton("Delete") { _, _ -> onYes() }
            .setNegativeButton("Cancel", null)
            .show()
    }

    private companion object {
        const val DURATION = 200L
    }
}
