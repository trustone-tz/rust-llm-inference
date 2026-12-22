package dev.rli.android

import android.content.ContentValues
import android.content.Context
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper

/** One message of a chat. */
class Turn(val role: String, val text: String, var caption: String = "")

class ChatRow(val id: Long, val title: String, val updated: Long)

/** Saved chats, in SQLite on the phone. */
class Store(context: Context) : SQLiteOpenHelper(context, "novaki.db", null, 1) {
    override fun onConfigure(db: SQLiteDatabase) = db.setForeignKeyConstraintsEnabled(true)

    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            "CREATE TABLE chats (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, " +
                "updated INTEGER NOT NULL)"
        )
        db.execSQL(
            "CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, " +
                "chat_id INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE, " +
                "role TEXT NOT NULL, text TEXT NOT NULL, caption TEXT NOT NULL DEFAULT '')"
        )
        db.execSQL("CREATE INDEX messages_chat ON messages(chat_id, id)")
    }

    override fun onUpgrade(db: SQLiteDatabase, old: Int, new: Int) {}

    /** A new chat titled by its first message; returns its id. */
    fun createChat(firstMessage: String): Long = writableDatabase.insertOrThrow(
        "chats", null,
        ContentValues().apply {
            put("title", firstMessage.lineSequence().first().take(80))
            put("updated", System.currentTimeMillis())
        },
    )

    fun addMessage(chat: Long, turn: Turn) = writableDatabase.run {
        beginTransaction()
        try {
            insertOrThrow("messages", null, ContentValues().apply {
                put("chat_id", chat)
                put("role", turn.role)
                put("text", turn.text)
                put("caption", turn.caption)
            })
            update("chats", ContentValues().apply { put("updated", System.currentTimeMillis()) },
                "id = ?", arrayOf(chat.toString()))
            setTransactionSuccessful()
        } finally {
            endTransaction()
        }
    }

    fun chats(): List<ChatRow> = readableDatabase.rawQuery(
        "SELECT id, title, updated FROM chats ORDER BY updated DESC", null,
    ).use { c -> generateSequence { if (c.moveToNext()) ChatRow(c.getLong(0), c.getString(1), c.getLong(2)) else null }.toList() }

    fun messages(chat: Long): List<Turn> = readableDatabase.rawQuery(
        "SELECT role, text, caption FROM messages WHERE chat_id = ? ORDER BY id", arrayOf(chat.toString()),
    ).use { c -> generateSequence { if (c.moveToNext()) Turn(c.getString(0), c.getString(1), c.getString(2)) else null }.toList() }

    fun exists(chat: Long): Boolean = readableDatabase.rawQuery(
        "SELECT 1 FROM chats WHERE id = ?", arrayOf(chat.toString()),
    ).use { it.moveToFirst() }

    fun delete(chat: Long) {
        writableDatabase.delete("chats", "id = ?", arrayOf(chat.toString()))
    }

    fun deleteAll() {
        writableDatabase.delete("chats", null, null)
    }
}
