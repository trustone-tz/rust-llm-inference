package dev.rli.android

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.text.Editable
import android.text.TextWatcher
import android.view.Gravity
import android.view.View
import android.view.ViewGroup.LayoutParams.MATCH_PARENT
import android.view.ViewGroup.LayoutParams.WRAP_CONTENT
import android.view.WindowInsets
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.ImageButton
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.PopupMenu
import android.widget.ProgressBar
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import java.io.File
import java.util.concurrent.Executors

/** One chat with a model from the app's files directory, run by the bundled rli-server. */
class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    private val ui = Handler(Looper.getMainLooper())
    private var call: Engine.Call? = null
    private var loading = false
    private var models: List<File> = emptyList()

    private lateinit var modelChip: TextView
    private lateinit var newChat: ImageButton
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
        if (engine == null) engine = Engine(applicationInfo.nativeLibraryDir, filesDir)
        buildViews()

        models = filesDir.listFiles { f -> f.name.endsWith(".gguf") }?.sortedBy { it.name }.orEmpty()
        if (models.isEmpty()) {
            modelChip.text = "No model"
            showEmpty("No models yet.\nCopy .gguf files into the app's storage:\nscripts/android_install.sh does it.")
            updateSend()
            return
        }
        val last = getPreferences(MODE_PRIVATE).getString(PREF_MODEL, null)
        load(engine!!.model ?: models.firstOrNull { it.name == last } ?: models.first())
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

    private fun load(model: File) {
        modelChip.text = "${label(model)}  ▾"
        if (model == engine?.model) {
            loading = false
            // The activity was recreated (a theme change, say): show the conversation again.
            for (m in history) {
                if (m.role == "user") bubble(m.text, user = true)
                else replyBubble().let { (reply, caption) ->
                    reply.text = m.text
                    caption.text = m.caption
                    caption.visibility = if (m.caption.isEmpty()) View.GONE else View.VISIBLE
                }
            }
            refreshEmpty()
            updateSend()
            return
        }
        call?.cancel()
        getPreferences(MODE_PRIVATE).edit().putString(PREF_MODEL, model.name).apply()
        chatId++
        history.clear()
        messages.removeAllViews()
        loading = true
        showEmpty("Loading ${label(model)}…", spinner = true)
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
                    refreshEmpty()
                }
                updateSend()
            }
        }
    }

    private fun pickModel() {
        if (models.size < 2 || call != null) return
        val menu = PopupMenu(this, modelChip)
        models.forEachIndexed { i, m -> menu.menu.add(0, i, i, label(m)) }
        menu.setOnMenuItemClickListener { load(models[it.itemId]); true }
        menu.show()
    }

    private fun clearChat() {
        call?.cancel()
        chatId++
        history.clear()
        messages.removeAllViews()
        refreshEmpty()
    }

    private fun onSend() {
        call?.let {
            it.cancel()
            return
        }
        val text = input.text.toString().trim()
        if (text.isEmpty() || loading) return
        input.text.clear()
        history.add(Turn("user", text))
        empty.visibility = View.GONE
        bubble(text, user = true)
        val (reply, caption) = replyBubble()
        val dots = typing(reply)

        val c = Engine.Call()
        call = c
        updateSend()
        val sent = history.map { it.role to it.text }
        val id = chatId
        val e = engine ?: return
        worker.execute {
            val out = StringBuilder()
            val result = runCatching {
                e.chat(sent, c) { piece ->
                    out.append(piece)
                    val shown = out.toString()
                    runOnUiThread {
                        ui.removeCallbacks(dots)
                        reply.text = shown
                        scrollToEnd()
                    }
                }
            }
            runOnUiThread {
                ui.removeCallbacks(dots)
                call = null
                updateSend()
                if (id != chatId) return@runOnUiThread
                val turn = Turn("assistant", out.toString()).also { if (out.isNotEmpty()) history.add(it) }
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
                turn.caption = caption.text.toString()
                scrollToEnd()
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

    private fun scrollToEnd() = scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }

    private fun buildViews() {
        val title = ImageView(this).apply {
            setImageResource(R.drawable.novaki_wordmark)
            contentDescription = "Novaki"
        }
        modelChip = TextView(this).apply {
            textSize = 14f
            setTextColor(color(R.color.text))
            setPadding(dp(12), dp(6), dp(12), dp(6))
            background = rounded(color(R.color.surface), 16)
            setOnClickListener { pickModel() }
        }
        newChat = ImageButton(this).apply {
            setImageResource(R.drawable.ic_new)
            setColorFilter(color(R.color.text))
            background = null
            contentDescription = "New chat"
            setOnClickListener { clearChat() }
        }
        val header = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setPadding(dp(16), dp(8), dp(8), dp(8))
            setBackgroundColor(color(R.color.bg))
            addView(title)
            addView(modelChip, LinearLayout.LayoutParams(WRAP_CONTENT, WRAP_CONTENT).apply { marginStart = dp(12) })
            addView(View(context), LinearLayout.LayoutParams(0, 0, 1f))
            addView(newChat, LinearLayout.LayoutParams(dp(48), dp(48)))
        }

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
            hint = "Message"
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
            background = GradientDrawable().apply {
                shape = GradientDrawable.OVAL
                setColor(color(R.color.accent))
            }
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

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(color(R.color.bg))
            addView(header)
            addView(divider())
            addView(body, LinearLayout.LayoutParams(MATCH_PARENT, 0, 1f))
            addView(divider())
            addView(bar)
        }
        // Edge to edge from Android 15: the header and input bar extend under the system bars.
        root.setOnApplyWindowInsetsListener { _, insets ->
            val bars = insets.getInsets(WindowInsets.Type.systemBars())
            val ime = insets.getInsets(WindowInsets.Type.ime())
            header.setPadding(dp(16) + bars.left, dp(8) + bars.top, dp(8) + bars.right, dp(8))
            bar.setPadding(dp(12) + bars.left, dp(8), dp(12) + bars.right, dp(10) + maxOf(bars.bottom, ime.bottom))
            if (ime.bottom > 0) scrollToEnd()
            WindowInsets.CONSUMED
        }
        setContentView(root)
        updateSend()
    }

    private fun divider() = View(this).apply {
        setBackgroundColor(color(R.color.divider))
        layoutParams = LinearLayout.LayoutParams(MATCH_PARENT, 1)
    }

    private fun rounded(fill: Int, radiusDp: Int) = GradientDrawable().apply {
        setColor(fill)
        cornerRadius = dp(radiusDp).toFloat()
    }

    private fun color(id: Int) = getColor(id)

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    private fun label(model: File) = model.name.removeSuffix(".gguf")

    private class Turn(val role: String, val text: String, var caption: String = "")

    companion object {
        private const val PREF_MODEL = "model"

        /** The conversation, kept with the engine across activity recreation. */
        private val history = mutableListOf<Turn>()

        /** Bumped when the conversation is cleared, so a reply still finishing stays out of the new one. */
        private var chatId = 0

        /** Outlives the activity across recreation, so the model stays loaded. */
        private var engine: Engine? = null
    }
}
