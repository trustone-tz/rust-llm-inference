package dev.rli.android

import android.app.Activity
import android.graphics.Typeface
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.widget.AdapterView
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.TextView
import java.io.File
import java.util.concurrent.Executors

/** One chat with a model from the app's files directory, run by the bundled rli-server. */
class MainActivity : Activity() {
    private val worker = Executors.newSingleThreadExecutor()
    private val history = mutableListOf<Pair<String, String>>()
    private var call: Engine.Call? = null

    private lateinit var picker: Spinner
    private lateinit var status: TextView
    private lateinit var messages: LinearLayout
    private lateinit var scroll: ScrollView
    private lateinit var input: EditText
    private lateinit var send: Button
    private lateinit var models: List<File>

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (engine == null) engine = Engine(applicationInfo.nativeLibraryDir, filesDir)
        buildViews()

        models = filesDir.listFiles { f -> f.name.endsWith(".gguf") }?.sortedBy { it.name }.orEmpty()
        if (models.isEmpty()) {
            status.text = "No models. Copy .gguf files into ${filesDir.path}\n" +
                "(scripts/android_install.sh does it from /data/local/tmp/rli)."
            send.isEnabled = false
            return
        }
        picker.adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, models.map { it.name }).apply {
            setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        }
        val loaded = models.indexOfFirst { it == engine!!.model }
        if (loaded >= 0) picker.setSelection(loaded)
        picker.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, pos: Int, id: Long) = load(models[pos])
            override fun onNothingSelected(parent: AdapterView<*>?) {}
        }
    }

    override fun onDestroy() {
        call?.cancel()
        worker.shutdown()
        if (isFinishing) {
            engine?.stop()
            engine = null
        }
        super.onDestroy()
    }

    private fun load(model: File) {
        if (model == engine?.model) {
            status.text = "${model.name} ready"
            send.isEnabled = true
            return
        }
        call?.cancel()
        send.isEnabled = false
        status.text = "Loading ${model.name}…"
        val e = engine ?: return
        worker.execute {
            val t0 = System.nanoTime()
            val error = runCatching { e.start(model) }.exceptionOrNull()
            val secs = (System.nanoTime() - t0) / 1e9
            runOnUiThread {
                if (error != null) {
                    status.text = error.message
                } else {
                    history.clear()
                    messages.removeAllViews()
                    status.text = "%s ready (loaded in %.1f s)".format(model.name, secs)
                    send.isEnabled = true
                }
            }
        }
    }

    private fun onSend() {
        call?.let {
            it.cancel()
            return
        }
        val text = input.text.toString().trim()
        if (text.isEmpty()) return
        input.text.clear()
        history.add("user" to text)
        bubble(text, user = true)
        val reply = bubble("…", user = false)
        val c = Engine.Call()
        call = c
        send.text = "Stop"
        status.text = "Generating…"
        val sent = history.toList()
        val e = engine ?: return
        worker.execute {
            val out = StringBuilder()
            val result = runCatching {
                e.chat(sent, c) { piece ->
                    out.append(piece)
                    val shown = out.toString()
                    runOnUiThread {
                        reply.text = shown
                        scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
                    }
                }
            }
            runOnUiThread {
                call = null
                send.text = "Send"
                if (out.isNotEmpty()) history.add("assistant" to out.toString())
                else reply.text = if (c.cancelled) "(stopped)" else "(no reply)"
                status.text = when {
                    c.cancelled -> "Stopped"
                    result.isFailure -> "Error: ${result.exceptionOrNull()?.message}\n${e.lastOutput()}"
                    else -> result.getOrNull()?.let { "%.1f tok/s".format(it) } ?: "Done"
                }
            }
        }
    }

    private fun bubble(text: String, user: Boolean): TextView {
        val v = TextView(this).apply {
            this.text = text
            textSize = 16f
            setTextIsSelectable(true)
            setPadding(dp(12), dp(8), dp(12), dp(8))
            setBackgroundColor(if (user) 0x332196F3 else 0x14888888)
            if (user) setTypeface(typeface, Typeface.BOLD)
        }
        messages.addView(v, LinearLayout.LayoutParams(
            LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT,
        ).apply { topMargin = dp(8) })
        scroll.post { scroll.fullScroll(View.FOCUS_DOWN) }
        return v
    }

    private fun buildViews() {
        picker = Spinner(this).apply { minimumHeight = dp(48) }
        status = TextView(this).apply { textSize = 13f; setPadding(dp(4), 0, dp(4), dp(4)) }
        messages = LinearLayout(this).apply { orientation = LinearLayout.VERTICAL }
        scroll = ScrollView(this).apply { addView(messages) }
        input = EditText(this).apply {
            hint = "Message"
            setSingleLine(false)
            maxLines = 5
        }
        send = Button(this).apply { text = "Send"; setOnClickListener { onSend() } }

        val bar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            addView(input, LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f))
            addView(send)
        }
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(8), dp(8), dp(8), dp(8))
            addView(picker)
            addView(status)
            addView(scroll, LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f))
            addView(bar)
        }
        // Edge to edge from Android 15: keep clear of the system bars and the keyboard.
        root.setOnApplyWindowInsetsListener { v, insets ->
            val i = insets.getInsets(WindowInsets.Type.systemBars() or WindowInsets.Type.ime())
            v.setPadding(i.left + dp(8), i.top + dp(8), i.right + dp(8), i.bottom + dp(8))
            WindowInsets.CONSUMED
        }
        setContentView(root)
    }

    private fun dp(v: Int) = (v * resources.displayMetrics.density).toInt()

    companion object {
        /** Outlives the activity across recreation, so the model stays loaded. */
        private var engine: Engine? = null
    }
}
