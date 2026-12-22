package dev.rli.android

import android.app.Activity
import android.app.AlertDialog
import android.content.Intent
import android.os.Bundle
import android.text.TextUtils
import android.text.format.DateUtils
import android.view.Gravity
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView

/** The saved chats, newest first: tap one to open it, or delete it. */
class HistoryActivity : Activity() {
    private lateinit var store: Store
    private lateinit var list: LinearLayout
    private lateinit var deleteAll: TextView

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        store = Store(this)
        deleteAll = TextView(this).apply {
            text = "Delete all"
            textSize = 14f
            setTextColor(color(R.color.error))
            gravity = Gravity.CENTER
            setPadding(dp(14), 0, dp(14), 0)
            background = ripple(rounded(color(R.color.bg), 20))
            setOnClickListener {
                confirm("Delete all chats?", "Every saved chat is removed from this phone.") {
                    store.deleteAll()
                    fill()
                }
            }
        }
        val header = subHeader("Chats", listOf(deleteAll)).apply { setPadding(dp(4), dp(8), dp(12), dp(8)) }
        deleteAll.layoutParams = LinearLayout.LayoutParams(WRAP_CONTENT, dp(40))
        list = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(0, dp(4), 0, dp(12))
        }
        setScreen(header, ScrollView(this).apply { addView(list) })
        fill()
    }

    private fun fill() {
        list.removeAllViews()
        val chats = store.chats()
        deleteAll.visibility = if (chats.isEmpty()) TextView.GONE else TextView.VISIBLE
        if (chats.isEmpty()) {
            list.addView(TextView(this).apply {
                text = "No saved chats yet."
                textSize = 16f
                gravity = Gravity.CENTER
                setTextColor(color(R.color.text_muted))
                setPadding(dp(24), dp(48), dp(24), 0)
            }, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
            return
        }
        for (chat in chats) list.addView(row(chat), LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT))
    }

    private fun row(chat: ChatRow): LinearLayout {
        val title = TextView(this).apply {
            text = chat.title
            textSize = 16f
            setTextColor(color(R.color.text))
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        val date = TextView(this).apply {
            text = DateUtils.getRelativeTimeSpanString(chat.updated, System.currentTimeMillis(), DateUtils.MINUTE_IN_MILLIS)
            textSize = 13f
            setTextColor(color(R.color.text_muted))
            setPadding(0, dp(2), 0, 0)
        }
        val text = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            addView(title)
            addView(date)
        }
        val delete = iconButton(R.drawable.ic_delete, "Delete chat", R.color.text_muted) {
            confirm("Delete this chat?", chat.title) {
                store.delete(chat.id)
                fill()
            }
        }
        return LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(20), dp(10), dp(8), dp(10))
            background = ripple(rounded(color(R.color.bg), 0))
            addView(text, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            addView(delete, LinearLayout.LayoutParams(dp(48), dp(48)))
            setOnClickListener {
                setResult(RESULT_OK, Intent().putExtra(CHAT, chat.id))
                finish()
            }
        }
    }

    private fun confirm(title: String, message: String, onYes: () -> Unit) {
        AlertDialog.Builder(this)
            .setTitle(title)
            .setMessage(message)
            .setPositiveButton("Delete") { _, _ -> onYes() }
            .setNegativeButton("Cancel", null)
            .show()
    }

    companion object {
        const val CHAT = "chat"
    }
}
