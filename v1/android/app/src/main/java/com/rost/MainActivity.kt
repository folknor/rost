package com.rost

import android.Manifest
import android.content.pm.PackageManager
import android.media.MediaRecorder
import android.os.Bundle
import android.os.VibrationEffect
import android.os.Vibrator
import android.util.Base64
import android.view.MotionEvent
import android.view.View
import android.widget.*
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import org.java_websocket.client.WebSocketClient
import org.java_websocket.handshake.ServerHandshake
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.net.URI

class MainActivity : AppCompatActivity() {
    private lateinit var statusText: TextView
    private lateinit var responseText: TextView
    private lateinit var recordButton: Button
    private lateinit var projectSpinner: Spinner
    private lateinit var vibrator: Vibrator

    private var webSocket: WebSocketClient? = null
    private var mediaRecorder: MediaRecorder? = null
    private var audioFile: File? = null
    private var isRecording = false
    private var projects = mutableListOf<String>()
    private var selectedProject: String? = null

    // TODO: Make this configurable
    private val serverUrl = "wss://plantasjen.folk-locrian.ts.net"

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        statusText = findViewById(R.id.statusText)
        responseText = findViewById(R.id.responseText)
        recordButton = findViewById(R.id.recordButton)
        projectSpinner = findViewById(R.id.projectSpinner)
        vibrator = getSystemService(VIBRATOR_SERVICE) as Vibrator

        requestPermissions()
        setupRecordButton()
        setupProjectSpinner()
        connectWebSocket()
    }

    private fun requestPermissions() {
        val permissions = arrayOf(
            Manifest.permission.RECORD_AUDIO,
            Manifest.permission.POST_NOTIFICATIONS
        )
        val needed = permissions.filter {
            ContextCompat.checkSelfPermission(this, it) != PackageManager.PERMISSION_GRANTED
        }
        if (needed.isNotEmpty()) {
            ActivityCompat.requestPermissions(this, needed.toTypedArray(), 1)
        }
    }

    private fun setupRecordButton() {
        recordButton.setOnTouchListener { _, event ->
            when (event.action) {
                MotionEvent.ACTION_DOWN -> {
                    if (selectedProject != null) {
                        startRecording()
                        vibrator.vibrate(VibrationEffect.createOneShot(50, VibrationEffect.DEFAULT_AMPLITUDE))
                    } else {
                        Toast.makeText(this, "Select a project first", Toast.LENGTH_SHORT).show()
                    }
                    true
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    if (isRecording) {
                        stopRecordingAndSend()
                    }
                    true
                }
                else -> false
            }
        }
    }

    private fun setupProjectSpinner() {
        projectSpinner.onItemSelectedListener = object : AdapterView.OnItemSelectedListener {
            override fun onItemSelected(parent: AdapterView<*>?, view: View?, pos: Int, id: Long) {
                if (projects.isNotEmpty()) {
                    selectedProject = projects[pos]
                    sendMessage(JSONObject().put("type", "select_project").put("name", selectedProject))
                }
            }
            override fun onNothingSelected(parent: AdapterView<*>?) {
                selectedProject = null
            }
        }
    }

    private fun connectWebSocket() {
        webSocket = object : WebSocketClient(URI(serverUrl)) {
            override fun onOpen(handshake: ServerHandshake?) {
                runOnUiThread {
                    statusText.text = "Connected"
                    statusText.setTextColor(0xFF44FF44.toInt())
                }
                sendMessage(JSONObject().put("type", "list_projects"))
            }

            override fun onMessage(message: String?) {
                message?.let { handleMessage(JSONObject(it)) }
            }

            override fun onClose(code: Int, reason: String?, remote: Boolean) {
                runOnUiThread {
                    statusText.text = "Disconnected"
                    statusText.setTextColor(0xFFFF4444.toInt())
                }
                // Reconnect after delay
                Thread.sleep(3000)
                connectWebSocket()
            }

            override fun onError(ex: Exception?) {
                runOnUiThread {
                    statusText.text = "Error: ${ex?.message}"
                    statusText.setTextColor(0xFFFF4444.toInt())
                }
            }
        }
        webSocket?.connect()
    }

    private fun handleMessage(msg: JSONObject) {
        runOnUiThread {
            when (msg.optString("type")) {
                "projects" -> {
                    projects.clear()
                    val arr = msg.getJSONArray("projects")
                    for (i in 0 until arr.length()) {
                        projects.add(arr.getJSONObject(i).getString("name"))
                    }
                    val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, projects)
                    adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
                    projectSpinner.adapter = adapter
                }
                "transcription" -> {
                    val text = msg.optString("text", "")
                    responseText.append("You: $text\n\n")
                }
                "response" -> {
                    val text = msg.optString("text", "")
                    responseText.append("Claude: $text\n\n")
                    vibrator.vibrate(VibrationEffect.createOneShot(100, VibrationEffect.DEFAULT_AMPLITUDE))
                }
                "status" -> {
                    val status = msg.optString("status", "")
                    recordButton.text = status
                }
                "permission_request" -> {
                    showPermissionDialog(msg)
                }
                "error" -> {
                    Toast.makeText(this, msg.optString("message"), Toast.LENGTH_LONG).show()
                }
            }
        }
    }

    private fun showPermissionDialog(msg: JSONObject) {
        vibrator.vibrate(VibrationEffect.createWaveform(longArrayOf(0, 200, 100, 200), -1))

        val requestId = msg.optString("request_id", "")
        val toolName = msg.optString("tool_name", "unknown")
        val toolInput = msg.optJSONObject("tool_input")?.toString(2) ?: "{}"

        AlertDialog.Builder(this)
            .setTitle("Permission: $toolName")
            .setMessage(toolInput)
            .setPositiveButton("Allow") { _, _ ->
                sendMessage(JSONObject()
                    .put("type", "permission_response")
                    .put("request_id", requestId)
                    .put("allowed", true))
            }
            .setNegativeButton("Deny") { _, _ ->
                sendMessage(JSONObject()
                    .put("type", "permission_response")
                    .put("request_id", requestId)
                    .put("allowed", false))
            }
            .setCancelable(false)
            .show()
    }

    private fun startRecording() {
        audioFile = File(cacheDir, "recording.m4a")
        mediaRecorder = MediaRecorder().apply {
            setAudioSource(MediaRecorder.AudioSource.MIC)
            setOutputFormat(MediaRecorder.OutputFormat.MPEG_4)
            setAudioEncoder(MediaRecorder.AudioEncoder.AAC)
            setAudioSamplingRate(44100)
            setAudioEncodingBitRate(128000)
            setOutputFile(audioFile?.absolutePath)
            prepare()
            start()
        }
        isRecording = true
        recordButton.text = "Recording..."
        recordButton.setBackgroundColor(0xFFFF4444.toInt())
    }

    private fun stopRecordingAndSend() {
        mediaRecorder?.apply {
            stop()
            release()
        }
        mediaRecorder = null
        isRecording = false
        recordButton.text = "Hold to Record"
        recordButton.setBackgroundColor(0xFF2196F3.toInt())

        audioFile?.let { file ->
            val audioData = Base64.encodeToString(file.readBytes(), Base64.NO_WRAP)
            sendMessage(JSONObject()
                .put("type", "audio")
                .put("audio", audioData)
                .put("format", "m4a")
                .put("project", selectedProject))
        }
    }

    private fun sendMessage(msg: JSONObject) {
        webSocket?.send(msg.toString())
    }

    override fun onDestroy() {
        super.onDestroy()
        webSocket?.close()
        mediaRecorder?.release()
    }
}
