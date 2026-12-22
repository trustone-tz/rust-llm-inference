package dev.rli.android

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Intent
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.Editable
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.inputmethod.InputMethodManager
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import java.io.File
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/** One chat with Novaki, run on the phone by the bundled rli-server. */
class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    private val ui = Handler(Looper.getMainLooper())
    private var call: Engine.Call? = null
    private var loading = false
    private lateinit var store: Store
    private lateinit var settings: Settings

    private lateinit var sidebar: Sidebar
    private lateinit var newChat: TextView
    private lateinit var messages: LinearLayout
    private lateinit var scroll: ScrollView
    private lateinit var empty: LinearLayout
    private lateinit var emptySpinner: ProgressBar
    private lateinit var emptyText: TextView
    private lateinit var emptyNote: TextView
    private lateinit var input: EditText
    private lateinit var send: ImageButton

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        store = Store(this)
        settings = Settings(this)
        if (engine == null) engine = Engine(applicationInfo.nativeLibraryDir, filesDir)
        buildViews()

        val model = File(filesDir, MODEL)
        if (!model.exists()) {
            showEmpty("Novaki's model isn't installed.\nscripts/android_install.sh copies it in.")
            updateSend()
            return
        }
        start(model)
    }

    override fun onDestroy() {
        call?.cancel()
        worker.shutdown()
        ui.removeCallbacksAndMessages(null)
        if (isFinishing) {
            engine?.stop()
            engine = null
        }
        super.onDestroy()
    }

    private fun start(model: File) {
        if (model == engine?.model) {
            loading = false
            // The activity was recreated (a theme change, say): show the conversation again.
            render()
            updateSend()
            return
        }
        loading = true
        showEmpty("Starting Novaki…", spinner = true)
        updateSend()
        val e = engine ?: return
        worker.execute {
            val error = runCatching { e.start(model) }.exceptionOrNull()
            runOnUiThread {
                loading = false
                if (error != null) {
                    empty.visibility = View.GONE
                    note(error.message ?: "The engine failed to start.", error = true)
                } else {
                    render()
                }
                updateSend()
            }
        }
    }

    /** Draws [history] afresh. */
    private fun render() {
        messages.removeAllViews()
        for (m in history) {
            if (m.role == "user") bubble(m.text, user = true)
            else replyBubble().let { (reply, caption) ->
                reply.text = m.text
                caption.text = m.caption
                caption.visibility = if (m.caption.isEmpty()) View.GONE else View.VISIBLE
            }
        }
        refreshEmpty()
    }

    private fun clearChat() {
        call?.cancel()
        generation++
        currentChat = null
        history.clear()
        render()
    }

    private fun openChat(id: Long) {
        call?.cancel()
        generation++
        currentChat = id
        history.clear()
        history.addAll(store.messages(id))
        render()
        scrollToEnd()
    }

    private fun onSend() {
        call?.let {
            it.cancel()
            return
        }
        val text = input.text.toString().trim()
        if (text.isEmpty() || loading) return
        input.text.clear()
        val chat = currentChat ?: store.createChat(text).also { currentChat = it }
        val asked = Turn("user", text)
        history.add(asked)
        store.addMessage(chat, asked)
        empty.visibility = View.GONE
        bubble(text, user = true)
        val (reply, caption) = replyBubble()
        val dots = typing(reply)

        val c = Engine.Call()
        call = c
        updateSend()
        val system = settings.systemPrompt.trim()
        val sent = (if (system.isEmpty()) emptyList() else listOf("system" to system)) +
            history.map { it.role to it.text }
        val options = settings.options()
        val id = generation
        val e = engine ?: return
        val out = StringBuilder()
        // The reply is drawn at most every RENDER_MS, not per token: laying out the growing text
        // ran on the fast cores the engine needs, and halved its speed (54 -> 27 tok/s).
        val pending = AtomicBoolean(false)
        val draw = Runnable {
            pending.set(false)
            ui.removeCallbacks(dots)
            val follow = atEnd()
            reply.text = synchronized(out) { out.toString() }
            if (follow) scrollToEnd()
        }
        worker.execute {
            val result = runCatching {
                e.chat(sent, options, c) { piece ->
                    synchronized(out) { out.append(piece) }
                    if (pending.compareAndSet(false, true)) ui.postDelayed(draw, RENDER_MS)
                }
            }
            runOnUiThread {
                ui.removeCallbacks(dots)
                ui.removeCallbacks(draw)
                if (out.isNotEmpty()) reply.text = out.toString()
                call = null
                updateSend()
                when {
                    c.cancelled -> {
                        if (out.isEmpty()) reply.text = "Stopped."
                        caption.text = "Stopped"
                    }
                    result.isFailure -> {
                        if (out.isEmpty()) (reply.parent as View).visibility = View.GONE
                        note("${result.exceptionOrNull()?.message}\n${e.lastOutput()}".trim(), error = true)
                    }
                    else -> {
                        if (out.isEmpty()) reply.text = "(no reply)"
                        caption.text = result.getOrNull()?.let { "%.1f tok/s".format(it) } ?: ""
                    }
                }
                caption.visibility = if (caption.text.isEmpty()) View.GONE else View.VISIBLE
                // A reply that finishes after its chat was left is still saved to that chat.
                if (out.isNotEmpty()) {
                    val turn = Turn("assistant", out.toString(), caption.text.toString())
                    if (store.exists(chat)) store.addMessage(chat, turn)
                    if (id == generation) history.add(turn)
                }
                if (id == generation) scrollToEnd()
            }
        }
    }

    /** Cycles dots in [view] until the first text arrives; returns the runnable to cancel. */
    private fun typing(view: TextView): Runnable {
        val frames = arrayOf("•", "• •", "• • •")
        var i = 0
        val tick = object : Runnable {
            override fun run() {
                view.text = frames[i++ % frames.size]
                ui.postDelayed(this, 350)
            }
        }
        tick.run()
        return tick
    }

    private fun updateSend() {
        val generating = call != null
        val ready = !loading && engine?.model != null
        send.setImageResource(if (generating) R.drawable.ic_stop else R.drawable.ic_send)
        send.contentDescription = if (generating) "Stop" else "Send"
        send.isEnabled = generating || (ready && input.text.isNotBlank())
        send.alpha = if (send.isEnabled) 1f else 0.4f
        input.isEnabled = ready
        newChat.isEnabled = ready
        newChat.alpha = if (ready) 1f else 0.4f
    }

    private fun refreshEmpty() {
        if (messages.childCount > 0) {
            empty.visibility = View.GONE
            return
        }
        if (engine?.model == null) return
        showEmpty("What can I help you with?", welcome = true)
    }

    private fun showEmpty(text: String, spinner: Boolean = false, welcome: Boolean = false) {
        empty.visibility = View.VISIBLE
        emptySpinner.visibility = if (spinner) View.VISIBLE else View.GONE
        emptyText.text = text
        emptyText.textSize = if (welcome) 24f else 16f
        emptyText.setTypeface(null, if (welcome) Typeface.BOLD else Typeface.NORMAL)
        emptyText.setTextColor(color(if (welcome) R.color.text else R.color.text_muted))
        emptyNote.visibility = if (welcome) View.VISIBLE else View.GONE
    }

    private fun bubble(text: String, user: Boolean): TextView {
        val view = TextView(this).apply {
            this.text = text
            textSize = 16f
            setLineSpacing(0f, 1.15f)
            setTextColor(color(R.color.text))
            // As on Novaki's chat page: the user's turns in a bubble, replies as plain text.
            if (user) {
                setPadding(dp(14), dp(9), dp(14), dp(9))
                background = rounded(color(R.color.bubble_user), 16)
                maxWidth = (resources.displayMetrics.widthPixels * 0.82).toInt()
            } else {
                setPadding(dp(4), dp(4), dp(4), 0)
            }
            setOnLongClickListener { copy(this.text.toString()); true }
        }
        val row = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = if (user) Gravity.END else Gravity.START
            addView(view, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT))
        }
        messages.addView(row, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { topMargin = dp(10) })
        scrollToEnd()
        return view
    }

    private fun replyBubble(): Pair<TextView, TextView> {
        val reply = bubble("", user = false)
        val caption = TextView(this).apply {
            textSize = 12f
            setTextColor(color(R.color.text_muted))
            setPadding(dp(4), dp(4), 0, 0)
            visibility = View.GONE
        }
        (reply.parent as LinearLayout).addView(caption)
        return reply to caption
    }

    private fun note(text: String, error: Boolean) {
        val view = TextView(this).apply {
            this.text = text
            textSize = 14f
            setTextColor(color(if (error) R.color.error else R.color.text_muted))
            setPadding(dp(14), dp(10), dp(14), dp(10))
            background = rounded(color(if (error) R.color.error_bg else R.color.surface), 12)
            setTextIsSelectable(true)
        }
        messages.addView(view, LinearLayout.LayoutParams(MATCH_PARENT, WRAP_CONTENT).apply { topMargin = dp(10) })
        scrollToEnd()
    }

    private fun copy(text: String) {
        getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("Novaki", text))
        // Android 13+ shows its own confirmation.
        if (android.os.Build.VERSION.SDK_INT < 33) Toast.makeText(this, "Copied", Toast.LENGTH_SHORT).show()
    }

    private fun hideKeyboard() {
        getSystemService(InputMethodManager::class.java).hideSoftInputFromWindow(input.windowToken, 0)
        input.clearFocus()
    }

    @Deprecated("Activity's own; Android 12 has no OnBackInvokedCallback")
    override fun onBackPressed() {
        // Android 13+ sends back to the sidebar's own callback while it is open.
        if (sidebar.isOpen) sidebar.close() else @Suppress("DEPRECATION") super.onBackPressed()
    }

    private fun scrollToEnd() = scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }

    /** Whether the conversation is scrolled to (near) its end, so a growing reply should follow. */
    private fun atEnd() = messages.bottom - (scroll.scrollY + scroll.height) < dp(96)

    private fun buildViews() {
        val title = ImageView(this).apply {
            setImageResource(R.drawable.novaki_wordmark)
            contentDescription = "Novaki"
            setPadding(dp(4), 0, 0, 0)
            // The drawable is 168 units tall with the star above the letters, so their body
            // (units 66-166) sits below its middle; lift it to the icons' centre line.
            translationY = -resources.getDimension(R.dimen.wordmark_height) * (116f - 84f) / 168f
        }
        newChat = TextView(this).apply {
            text = "New chat"
            textSize = 14f
            setTextColor(color(R.color.text))
            gravity = Gravity.CENTER_VERTICAL
            val icon = getDrawable(R.drawable.ic_new_chat)!!.mutate().apply { setTint(color(R.color.text)) }
            setCompoundDrawablesRelativeWithIntrinsicBounds(icon, null, null, null)
            compoundDrawablePadding = dp(8)
            setPadding(dp(14), 0, dp(16), 0)
            background = ripple(rounded(color(R.color.surface), 20))
            setOnClickListener { clearChat() }
        }
        sidebar = Sidebar(
            this, store,
            current = { currentChat },
            onOpen = ::openChat,
            onNew = ::clearChat,
            onSettings = { startActivity(Intent(this, SettingsActivity::class.java)) },
            // null: every chat was deleted.
            onDeleted = { id -> if (id == null || id == currentChat) clearChat() },
        )
        val menu = iconButton(R.drawable.ic_menu, "Chats") {
            hideKeyboard()
            sidebar.open()
        }
        val header = headerRow(listOf(menu, title), listOf(newChat)).apply {
            // The menu's lines start 4 + 12 + 3 dp from the left edge (padding, button, the
            // icon's own inset): the pill ends as far from the right one.
            setPadding(dp(4), dp(8), dp(19), dp(8))
        }
        menu.layoutParams = LinearLayout.LayoutParams(dp(48), dp(48))
        newChat.layoutParams = LinearLayout.LayoutParams(WRAP_CONTENT, dp(40))

        messages = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(12), dp(4), dp(12), dp(12))
        }
        scroll = ScrollView(this).apply {
            isFillViewport = true
            addView(messages)
        }
        emptySpinner = ProgressBar(this)
        emptyText = TextView(this).apply {
            textSize = 16f
            gravity = Gravity.CENTER
            setTextColor(color(R.color.text_muted))
            setPadding(dp(32), dp(12), dp(32), 0)
        }
        emptyNote = TextView(this).apply {
            text = "Novaki runs on this phone, offline.\nIts replies can be wrong, so check anything important."
            textSize = 13f
            gravity = Gravity.CENTER
            setTextColor(color(R.color.text_muted))
            setPadding(dp(32), dp(12), dp(32), 0)
        }
        empty = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            gravity = Gravity.CENTER
            addView(emptySpinner)
            addView(emptyText)
            addView(emptyNote)
        }
        val body = FrameLayout(this).apply {
            addView(scroll, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
            addView(empty, FrameLayout.LayoutParams(MATCH_PARENT, MATCH_PARENT))
        }

        input = EditText(this).apply {
            hint = "Message Novaki"
            textSize = 16f
            setTextColor(color(R.color.text))
            setHintTextColor(color(R.color.text_muted))
            background = rounded(color(R.color.surface), 24)
            setPadding(dp(16), dp(12), dp(16), dp(12))
            minHeight = dp(48)
            maxLines = 5
            addTextChangedListener(object : TextWatcher {
                override fun beforeTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
                override fun onTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) {}
                override fun afterTextChanged(s: Editable?) = updateSend()
            })
        }
        send = ImageButton(this).apply {
            background = ripple(GradientDrawable().apply {
                shape = GradientDrawable.OVAL
                setColor(color(R.color.accent))
            })
            setColorFilter(color(R.color.on_accent))
            setOnClickListener { onSend() }
        }
        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.BOTTOM
            setPadding(dp(12), dp(8), dp(12), dp(10))
            setBackgroundColor(color(R.color.bg))
            addView(input, LinearLayout.LayoutParams(0, WRAP_CONTENT, 1f))
            addView(send, LinearLayout.LayoutParams(dp(48), dp(48)).apply { marginStart = dp(8) })
        }

        setScreen(header, body, bar, overlay = sidebar.view, onKeyboard = { scrollToEnd() })
        updateSend()
    }

    companion object {
        private const val RENDER_MS = 100L

        /** The one model the app runs, in its files directory. */
        private const val MODEL = "novaki.gguf"

        /** The open chat's id in the [Store], or null before its first message. */
        private var currentChat: Long? = null

        /** The open chat's messages, kept with the engine across activity recreation. */
        private val history = mutableListOf<Turn>()

        /** Bumped when another chat is opened, so a reply still finishing stays out of it. */
        private var generation = 0

        /** Outlives the activity across recreation, so the model stays loaded. */
        private var engine: Engine? = null
    }
}
