package dev.rli.android

import java.io.File
import java.net.HttpURLConnection
import java.net.URL
import org.json.JSONArray
import org.json.JSONObject

/**
 * The bundled rli-server (packaged as `librli_server.so`, since only the native library directory
 * may hold programs an app runs), serving one model on 127.0.0.1.
 */
class Engine(private val nativeDir: String, private val dataDir: File) {
    private var process: Process? = null
    private val log = ArrayDeque<String>()
    private val pidFile = File(dataDir, "rli-server.pid")

    val model: File? get() = current
    private var current: File? = null

    /** Starts the server on [model] and blocks until it answers, or throws with its last output. */
    fun start(model: File) {
        stop()
        killStale()
        synchronized(log) { log.clear() }
        val bin = File(nativeDir, "librli_server.so").path
        val threads = fastCores()?.let { " --threads $it" } ?: ""
        // The shell records the server's pid, which it keeps through exec, so a server left
        // behind by a killed app process can be stopped on the next start.
        val p = ProcessBuilder(
            "/system/bin/sh", "-c",
            "echo \$\$ > \"\$0\"; exec \"\$1\" -m \"\$2\" --host 127.0.0.1 --port $PORT$threads",
            pidFile.path, bin, model.path,
        ).redirectErrorStream(true).start()
        process = p
        current = model
        Thread {
            try {
                p.inputStream.bufferedReader().forEachLine { line ->
                    synchronized(log) {
                        log.addLast(line)
                        if (log.size > 50) log.removeFirst()
                    }
                }
            } catch (_: java.io.IOException) {
                // stop() closes the stream under this read: that is how the output ends.
            }
        }.apply { isDaemon = true }.start()

        while (true) {
            if (!p.isAlive) {
                current = null
                throw IllegalStateException("rli-server exited (${p.exitValue()}):\n${lastOutput()}")
            }
            if (healthy()) return
            Thread.sleep(200)
        }
    }

    fun stop() {
        process?.let {
            it.destroy()
            it.waitFor()
        }
        process = null
        current = null
        pidFile.delete()
    }

    /**
     * The cores at least half as capable as the best, as the kernel rates them (`cpu_capacity`), or
     * null where it doesn't say. Phones mix fast and slow cores, and a token's work split evenly
     * across all of them waits for the slow ones: on a Galaxy A07 (2 Cortex-A76 and 6 Cortex-A55),
     * novaki decodes 54 tok/s on the 2 fast cores and 28 on all 8.
     */
    private fun fastCores(): Int? {
        val caps = File("/sys/devices/system/cpu").listFiles { f -> f.name.matches(Regex("cpu\\d+")) }
            ?.mapNotNull { File(it, "cpu_capacity").takeIf(File::canRead)?.readText()?.trim()?.toIntOrNull() }
            .orEmpty()
        val best = caps.maxOrNull() ?: return null
        return caps.count { it * 2 >= best }
    }

    fun lastOutput(): String = synchronized(log) { log.takeLast(8).joinToString("\n") }

    private fun killStale() {
        val pid = pidFile.takeIf { it.exists() }?.readText()?.trim()?.toIntOrNull() ?: return
        val cmdline = File("/proc/$pid/cmdline").takeIf { it.exists() }?.readText() ?: ""
        if ("librli_server" in cmdline) android.os.Process.killProcess(pid)
        pidFile.delete()
    }

    private fun healthy(): Boolean = try {
        val c = URL("$BASE/healthz").openConnection() as HttpURLConnection
        c.connectTimeout = 500
        c.readTimeout = 500
        try { c.responseCode == 200 } finally { c.disconnect() }
    } catch (_: java.io.IOException) {
        false
    }

    /**
     * Streams a reply to [messages] (role, content) under [options], calling [onText] with each piece of text.
     * Returns the decode speed in tokens a second, or null if the server sent none. Cancelled by
     * [Call.cancel] from another thread, which closes the connection: the server then stops.
     */
    fun chat(messages: List<Pair<String, String>>, options: Options, call: Call, onText: (String) -> Unit): Double? {
        val body = JSONObject()
            .put("stream", true)
            .put("temperature", options.temperature)
            .put("max_tokens", options.maxTokens)
            .put("repeat_penalty", options.repeatPenalty)
            .put("stream_options", JSONObject().put("include_usage", true))
            .put("messages", JSONArray(messages.map { (role, content) ->
                JSONObject().put("role", role).put("content", content)
            }))
        val c = URL("$BASE/v1/chat/completions").openConnection() as HttpURLConnection
        call.connection = c
        // A stop that came before the connection existed: cancel() had nothing to close.
        if (call.cancelled) {
            c.disconnect()
            return null
        }
        c.requestMethod = "POST"
        c.doOutput = true
        c.setRequestProperty("Content-Type", "application/json")
        c.outputStream.use { it.write(body.toString().toByteArray()) }
        if (c.responseCode != 200) {
            val err = c.errorStream?.bufferedReader()?.readText() ?: ""
            c.disconnect()
            throw IllegalStateException("HTTP ${c.responseCode}: $err")
        }
        var speed: Double? = null
        try {
            c.inputStream.bufferedReader().useLines { lines ->
                for (line in lines) {
                    if (call.cancelled) break
                    if (!line.startsWith("data: ")) continue
                    val data = line.removePrefix("data: ")
                    if (data == "[DONE]") break
                    val event = JSONObject(data)
                    event.optJSONObject("timings")?.let { speed = it.optDouble("predicted_per_second") }
                    val choices = event.optJSONArray("choices") ?: continue
                    if (choices.length() == 0) continue
                    val delta = choices.getJSONObject(0).optJSONObject("delta") ?: continue
                    // optString turns a JSON null into "null".
                    if (delta.isNull("content")) continue
                    val text = delta.getString("content")
                    if (text.isNotEmpty()) onText(text)
                }
            }
        } finally {
            c.disconnect()
        }
        return speed
    }

    /**
     * How to sample a reply. [maxTokens] matters: the model can repeat itself until its context is
     * full (4081 tokens for one story), which nobody reads and which slows every turn after it.
     */
    class Options(val temperature: Double, val maxTokens: Int, val repeatPenalty: Double)

    class Call {
        @Volatile var connection: HttpURLConnection? = null
        @Volatile var cancelled = false
        fun cancel() {
            cancelled = true
            // Closing the socket wakes the read in chat(), and the server stops generating when
            // its client goes. Not on the caller's thread: that is the UI's.
            val c = connection ?: return
            Thread { c.disconnect() }.start()
        }
    }

    companion object {
        const val PORT = 18080
        const val BASE = "http://127.0.0.1:$PORT"
    }
}
