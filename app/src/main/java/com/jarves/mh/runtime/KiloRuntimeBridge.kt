package com.jarves.mh.runtime

import android.content.Context
import android.util.Log
import androidx.core.content.ContextCompat
import com.jarves.mh.R
import com.jarves.mh.ui.AppStrings
import com.jarves.mh.model.ChangeItem
import com.jarves.mh.model.ChatMessage
import com.jarves.mh.model.DevStack
import com.jarves.mh.model.ProviderKind
import com.jarves.mh.model.ProviderProtocol
import com.jarves.mh.model.ProviderProfile
import com.jarves.mh.model.ProjectKind
import com.jarves.mh.model.RuntimeEvent
import com.jarves.mh.model.ToolRequest
import com.jarves.mh.model.providerProtocolForAgent
import java.io.File
import java.io.RandomAccessFile
import java.util.Locale
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.NonCancellable
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

/**
 * Tests [KiloConfigBuilder] without a rootfs: the API key is never written to disk,
 * it is referenced through an environment variable Kilo reads at startup.
 */
internal object KiloConfigBuilder {
    /** Environment variable that carries the saved key for a provider kind. */
    fun keyEnvFor(kind: ProviderKind): String = when (kind) {
        ProviderKind.ANTHROPIC -> "ANTHROPIC_API_KEY"
        ProviderKind.LLM_ROUTER -> "OPENROUTER_API_KEY"
        ProviderKind.DEEPSEEK -> "DEEPSEEK_API_KEY"
        else -> SHARED_KEY_ENV
    }

    /** Built-in Kilo provider id, or a custom id when the gateway needs a declaration. */
    fun providerIdFor(profile: ProviderProfile): String = when (profile.kind) {
        ProviderKind.ANTHROPIC -> if (needsCustomProvider(profile)) "mh-anthropic" else "anthropic"
        ProviderKind.LLM_ROUTER -> if (needsCustomProvider(profile)) "mh-openrouter" else "openrouter"
        ProviderKind.DEEPSEEK -> if (needsCustomProvider(profile)) "mh-deepseek" else "deepseek"
        ProviderKind.KIMI -> "mh-kimi"
        ProviderKind.OPENCODE_GO -> "mh-opencode-go"
        ProviderKind.NVIDIA_NIM -> "mh-nvidia"
        ProviderKind.CUSTOM -> "mh-custom"
        ProviderKind.OPENCODE_ZEN, ProviderKind.CLAUDE -> "anthropic"
    }

    /** `--model` uses Kilo's providerID/modelID format; model ids may contain slashes. */
    fun modelFor(profile: ProviderProfile): String = "${providerIdFor(profile)}/${profile.model}"

    /**
     * A custom provider declaration is required for gateways Kilo does not ship,
     * and whenever the user replaced a built-in provider's official endpoint.
     */
    fun needsCustomProvider(profile: ProviderProfile): Boolean {
        if (profile.kind in setOf(
                ProviderKind.KIMI, ProviderKind.OPENCODE_GO, ProviderKind.NVIDIA_NIM, ProviderKind.CUSTOM,
            )
        ) return true
        val url = profile.resolvedBaseUrl.trim().trimEnd('/')
        return url.isNotBlank() && url != profile.kind.defaultBaseUrl.trim().trimEnd('/')
    }

    /**
     * Custom gateways carry their wire protocol in [ProviderProfile.dshApi];
     * other kinds use the protocol fixed by their provider definition.
     */
    private fun protocolFor(profile: ProviderProfile): ProviderProtocol =
        if (profile.kind == ProviderKind.CUSTOM) {
            when (profile.dshApi) {
                "openai-completions" -> ProviderProtocol.OPENAI_CHAT
                "openai-responses" -> ProviderProtocol.OPENAI_RESPONSES
                else -> ProviderProtocol.ANTHROPIC_GATEWAY
            }
        } else {
            providerProtocolForAgent(profile, com.jarves.mh.model.AgentKind.KILO_CODE)
        }

    /** Vercel AI SDK package implementing the gateway's wire protocol. */
    fun npmPackageFor(profile: ProviderProfile): String = when (protocolFor(profile)) {
        ProviderProtocol.ANTHROPIC, ProviderProtocol.ANTHROPIC_GATEWAY, ProviderProtocol.CLAUDE_LOGIN ->
            "@ai-sdk/anthropic"
        ProviderProtocol.OPENAI_CHAT, ProviderProtocol.OPENROUTER -> "@ai-sdk/openai-compatible"
        ProviderProtocol.OPENAI_RESPONSES -> "@ai-sdk/openai"
    }

    /**
     * Builds `~/.config/kilo/kilo.json`. Only provider endpoints and MCP servers
     * go into this file; the secret is passed through [keyEnvFor] in the process
     * environment so it can never be persisted or leaked into a log.
     */
    fun build(profile: ProviderProfile, mcpServers: Map<String, JSONObject>): String {
        val config = JSONObject()
        if (needsCustomProvider(profile)) {
            val model = if (profile.model.isBlank()) profile.kind.defaultModel else profile.model
            val provider = JSONObject()
                .put("env", JSONArray().put(keyEnvFor(profile.kind)))
                .put("npm", npmPackageFor(profile))
                .put(
                    "options",
                    JSONObject().put("baseURL", profile.resolvedBaseUrl.trim().trimEnd('/')),
                )
                .put(
                    "models",
                    JSONObject().put(
                        model,
                        JSONObject()
                            .put("name", model)
                            .put("limit", JSONObject().put("context", DEFAULT_CONTEXT).put("output", DEFAULT_OUTPUT)),
                    ),
                )
            config.put("provider", JSONObject().put(providerIdFor(profile), provider))
        }
        if (mcpServers.isNotEmpty()) {
            val mcp = JSONObject()
            mcpServers.toSortedMap().forEach { (name, server) -> mcp.put(name, server) }
            config.put("mcp", mcp)
        }
        return config.toString()
    }

    const val SHARED_KEY_ENV = "MH_KILO_API_KEY"
    private const val DEFAULT_CONTEXT = 200_000
    private const val DEFAULT_OUTPUT = 16_384
}

/** One classified line of Kilo's `--format json` event stream. */
internal sealed interface KiloEvent {
    data class Text(val text: String) : KiloEvent
    data class Reasoning(val text: String) : KiloEvent
    data class ToolStarted(val name: String, val detail: String) : KiloEvent
    data class ToolCompleted(val name: String, val summary: String) : KiloEvent
    data class Failed(val message: String) : KiloEvent
    data class Diagnostic(val text: String) : KiloEvent
    data object Ignored : KiloEvent
}

/** Stateful parser for Kilo Code's newline-delimited JSON events and plain stderr lines. */
internal class KiloJsonEventParser {
    private val toolNames = mutableMapOf<String, String>()

    fun parse(line: String): KiloEvent {
        val raw = line.trim()
        if (raw.isBlank()) return KiloEvent.Ignored
        val frame = runCatching { JSONObject(raw) }.getOrNull()
            ?: return KiloEvent.Diagnostic(raw.take(MAX_DIAGNOSTIC_CHARS))
        return when (frame.optString("type")) {
            "text" -> frame.optJSONObject("part")?.optString("text").orEmpty()
                .let { if (it.isBlank()) KiloEvent.Ignored else KiloEvent.Text(it) }
            "reasoning" -> frame.optJSONObject("part")?.optString("text").orEmpty()
                .let { if (it.isBlank()) KiloEvent.Ignored else KiloEvent.Reasoning(it) }
            "tool_use" -> parseTool(frame.optJSONObject("part") ?: return KiloEvent.Ignored)
            "error" -> KiloEvent.Failed(
                errorMessage(frame.opt("error")).meaningful("Kilo Code reported an error"),
            )
            else -> KiloEvent.Ignored
        }
    }

    /** `kilo run` emits either a plain message or a structured provider error object. */
    private fun errorMessage(value: Any?): String = when (value) {
        is String -> value
        is JSONObject -> value.optString("message")
            .ifBlank { value.optJSONObject("data")?.optString("message").orEmpty() }
            .ifBlank { value.optString("name") }
        else -> ""
    }

    private fun parseTool(part: JSONObject): KiloEvent {
        val id = part.optString("id")
        val name = part.optString("tool").ifBlank { "Tool" }
        val state = part.optJSONObject("state") ?: return KiloEvent.Ignored
        val detail = when (state.optString("status")) {
            "completed" -> {
                val output = state.optString("output").ifBlank {
                    state.optJSONObject("metadata")?.optString("summary").orEmpty()
                }
                compact(output.ifBlank { "$name completed" })
            }
            "error" -> compact(
                state.optString("error").ifBlank { "$name failed" },
            )
            else -> return KiloEvent.Ignored
        }
        // Kilo emits a terminal tool part only; surface a start frame for the UI.
        val display = displayName(id, name)
        return KiloEvent.ToolCompleted(display, detail)
    }

    private fun displayName(id: String, name: String): String {
        if (id.isBlank()) return name
        return toolNames.getOrPut(id) { name }
    }

    private fun String.meaningful(fallback: String): String =
        trim().takeIf { it.isNotBlank() && !equals("null", ignoreCase = true) } ?: fallback

    private fun compact(value: String): String =
        value.replace(Regex("\\s+"), " ").trim().take(MAX_TOOL_SUMMARY)

    private companion object {
        const val MAX_DIAGNOSTIC_CHARS = 500
        const val MAX_TOOL_SUMMARY = 180
    }
}

/**
 * [RuntimeBridge] driving Kilo Code CLI inside Ubuntu 20.04 ARM64 PRoot.
 *
 * Kilo runs headless with `kilo run --yolo --format json`, which emits one JSON
 * object per line for text, reasoning, tool results and errors. `--yolo` matches
 * the harness's existing full-access policy inside PRoot; when autonomous
 * permissions are enabled the bridge also adds `--auto`. Keys come from Android
 * Keystore vault and travel only in the child environment; endpoint settings
 * and MCP servers live in `~/.config/kilo/kilo.json`.
 */
class KiloRuntimeBridge(
    private val context: Context,
    private val secretFor: (ProviderProfile) -> String?,
    private val autoApprove: () -> Boolean = { false },
) : RuntimeBridge {
    private val installer = RuntimeInstaller(context)
    private val checkpoints = WorkspaceCheckpoints(context.filesDir, context)
    private val eventBus = MutableSharedFlow<RuntimeEvent>(extraBufferCapacity = 64)
    override val events: Flow<RuntimeEvent> = eventBus
    private val finishedSessions = ConcurrentHashMap.newKeySet<String>()
    @Volatile private var activeProcess: Process? = null
    @Volatile private var activeSessionId: String? = null
    @Volatile private var userStopRequested: Boolean = false
    @Volatile private var activeProjectSlug: String? = null
    @Volatile private var taskStartedAtElapsedRealtime: Long = 0L
    @Volatile private var lastForegroundProgressAt: Long = 0L
    @Volatile private var foregroundResultPosted: Boolean = false
    @Volatile private var lastThinkingUpdateAt: Long = 0L
    @Volatile private var thinkingBlockId: Long = 0L

    override suspend fun startSession(
        projectId: String,
        projectSlug: String,
        projectKind: ProjectKind,
        prompt: String,
        conversationHistory: List<ChatMessage>,
        provider: ProviderProfile,
        selectedSkill: String?,
    ): String = withContext(Dispatchers.IO + NonCancellable) {
        val sessionId = UUID.randomUUID().toString()
        finishedSessions.remove(sessionId)
        activeSessionId = sessionId
        userStopRequested = false
        activeProjectSlug = projectSlug
        taskStartedAtElapsedRealtime = android.os.SystemClock.elapsedRealtime()
        lastForegroundProgressAt = 0L
        foregroundResultPosted = false
        lastThinkingUpdateAt = 0L
        thinkingBlockId = 0L
        eventBus.emit(RuntimeEvent.SessionStarted(sessionId))
        pushForegroundProgress(R.string.rt_bridge_starting, "Kilo Code")

        val secret = secretFor(provider).orEmpty().ifBlank { localServerPlaceholderKey(provider) }
        if (secret.isBlank()) {
            eventBus.emit(RuntimeEvent.SessionFailed(sessionId, "No API key is saved for ${provider.kind.title}."))
            return@withContext sessionId
        }
        if (provider.kind == ProviderKind.CLAUDE) {
            eventBus.emit(
                RuntimeEvent.SessionFailed(
                    sessionId,
                    "Claude subscription login is not supported by Kilo Code. Pick a key-based provider in Settings.",
                ),
            )
            return@withContext sessionId
        }

        var skillSession: AgentSkillSession? = null
        runCatching {
            RuntimeTaskController.stopAction = {
                userStopRequested = true
                activeProcess?.let { running ->
                    Thread {
                        running.destroy()
                        Thread.sleep(500)
                        if (running.isAlive) running.destroyForcibly()
                    }.start()
                }
            }
            startForegroundRuntime(projectSlug)
            val installed = installer.installedRuntime()
            check(installer.isAgentInstalled(com.jarves.mh.model.AgentKind.KILO_CODE)) {
                "Kilo Code is not installed. Open Settings → Coding agent to install it."
            }
            val workspace = checkpoints.ensureWorkspace(projectId)
            checkpoints.createCheckpoint(projectId, workspace)
            val before = checkpoints.snapshot(workspace)

            val guestWorkspacePath = "/workspace/$projectSlug"
            skillSession = AgentSkillSession.prepare(
                context, installed, com.jarves.mh.model.AgentKind.KILO_CODE,
                projectId, workspace, guestWorkspacePath, selectedSkill,
            )
            writeConfig(installed, provider, skillSession?.mcpServers.orEmpty())
            val environment = linkedMapOf(
                KiloConfigBuilder.keyEnvFor(provider.kind) to secret,
                "KILO_DATA_COLLECTION" to "deny",
                "DISABLE_TELEMETRY" to "1",
            )
            val request = skillSession?.prompt(prompt, selectedSkill) ?: prompt
            val contextPrompt = buildContextPrompt(request, conversationHistory, guestWorkspacePath, projectKind)
            val command = buildList {
                add(RuntimeInstaller.KILO_GUEST_PATH)
                add("run")
                add("--format")
                add("json")
                // The harness already grants full tool access inside its private PRoot
                // boundary (Claude uses an allow hook, dsh uses danger-full-access).
                // Plain `kilo run` auto-rejects headless permissions, so always skip
                // that gate; --auto adds autonomous tracked-task approvals on top.
                add("--yolo")
                if (autoApprove()) add("--auto")
                add("--model")
                add(KiloConfigBuilder.modelFor(provider))
                addAll(skillSession?.arguments.orEmpty())
                add("--")
                add(contextPrompt)
            }
            Log.d("KiloBridge", "Model: ${KiloConfigBuilder.modelFor(provider)}, autonomous: ${autoApprove()}")
            val process = installer.process(
                installed.proot,
                installed.rootfs,
                workspace,
                environment,
                command,
                guestWorkspacePath = guestWorkspacePath,
                extraBinds = skillSession?.binds.orEmpty(),
                emulateHardLinks = false,
            )
            activeProcess = process
            if (userStopRequested) process.destroy()
            coroutineScope {
                val parser = KiloJsonEventParser()
                val nativeProcess = process as? NativeSpawnProcess
                    ?: error("Unsupported Android runtime process")
                var outputOffset = 0L
                val pendingOutput = StringBuilder()
                var lastDiagnostic = ""
                var failure = ""
                while (process.isAlive || nativeProcess.outputFile.length() > outputOffset) {
                    val available = nativeProcess.outputFile.length() - outputOffset
                    if (available <= 0) {
                        delay(50)
                        continue
                    }
                    val bytes = ByteArray(minOf(available, 16L * 1024).toInt())
                    val count = RandomAccessFile(nativeProcess.outputFile, "r").use { file ->
                        file.seek(outputOffset)
                        file.read(bytes)
                    }
                    if (count <= 0) continue
                    outputOffset += count
                    pendingOutput.append(bytes.decodeToString(0, count))
                    var newline = pendingOutput.indexOf("\n")
                    while (newline >= 0) {
                        val line = pendingOutput.substring(0, newline).trimEnd('\r')
                        pendingOutput.delete(0, newline + 1)
                        if (line.isNotBlank()) {
                            Log.d("KiloBridge", "OUTPUT: ${line.take(400)}")
                            when (val event = parser.parse(line)) {
                                is KiloEvent.Text -> {
                                    eventBus.emit(RuntimeEvent.AssistantDelta(sessionId, event.text))
                                    pushForegroundProgress(R.string.rt_bridge_working, "Kilo Code")
                                }
                                is KiloEvent.Reasoning -> emitReasoning(sessionId, event.text)
                                is KiloEvent.ToolStarted -> {
                                    eventBus.emit(RuntimeEvent.ToolStarted(sessionId, event.name, event.detail))
                                    pushForegroundProgress(R.string.rt_bridge_running_tool, event.name)
                                }
                                is KiloEvent.ToolCompleted ->
                                    eventBus.emit(RuntimeEvent.ToolCompleted(sessionId, event.name, event.summary))
                                is KiloEvent.Failed -> {
                                    failure = event.message
                                    Log.w("KiloBridge", "Kilo error event: ${event.message}")
                                }
                                is KiloEvent.Diagnostic -> lastDiagnostic = event.text.takeLast(500)
                                KiloEvent.Ignored -> Unit
                            }
                        }
                        newline = pendingOutput.indexOf("\n")
                    }
                }
                pendingOutput.toString().trim().takeIf(String::isNotBlank)?.let { line ->
                    when (val event = parser.parse(line)) {
                        is KiloEvent.Text -> eventBus.emit(RuntimeEvent.AssistantDelta(sessionId, event.text))
                        is KiloEvent.Reasoning -> emitReasoning(sessionId, event.text)
                        is KiloEvent.Failed -> failure = event.message
                        else -> Unit
                    }
                }
                val exit = process.waitFor()
                Log.d("KiloBridge", "Process exited with code $exit")
                val changed = checkpoints.changedFiles(workspace, before)
                if (changed.isNotEmpty()) {
                    checkpoints.saveChangedPaths(projectId, changed)
                    val details = checkpoints.buildChangeDetails(
                        projectId, workspace, checkpoints.readChangedPaths(projectId),
                    )
                    eventBus.emit(RuntimeEvent.FilesChanged(sessionId, details))
                } else if (!File(checkpoints.checkpointDir(projectId), "changes.json").isFile) {
                    acceptLastChanges(projectId)
                }
                if (exit == 0 && failure.isBlank() && !userStopRequested) {
                    emitCompletedOnce(sessionId)
                    finishForegroundRuntime(
                        completed = true,
                        projectName = projectSlug,
                        detail = AppStrings.get(context, R.string.rt_bridge_finished_in, "Kilo Code", projectSlug),
                    )
                } else {
                    if (userStopRequested) throw KiloSessionException("Stopped by user")
                    error(
                        failure.ifBlank {
                            val detail = lastDiagnostic.takeIf(String::isNotBlank)?.let { ": ${it.take(300)}" }.orEmpty()
                            "Kilo Code stopped with exit code $exit$detail"
                        },
                    )
                }
            }
        }.onFailure { error ->
            Log.e("KiloBridge", "Session failed", error)
            val message = friendlyError(error)
            emitFailureOnce(sessionId, message)
            if (userStopRequested) {
                cancelForegroundRuntime()
            } else {
                finishForegroundRuntime(completed = false, projectName = projectSlug, detail = message)
            }
        }
        skillSession?.close()
        activeProcess = null
        activeSessionId = null
        RuntimeTaskController.stopAction = null
        sessionId
    }

    private fun writeConfig(installed: InstalledRuntime, provider: ProviderProfile, mcpServers: Map<String, JSONObject>) {
        val target = File(installed.rootfs, KILO_CONFIG_HOST_PATH)
        target.parentFile?.mkdirs()
        target.writeText(KiloConfigBuilder.build(provider, mcpServers))
    }

    override suspend fun respondToApproval(request: ToolRequest, approved: Boolean) {
        // Headless runs answer permission prompts themselves (--auto) or reject
        // them; there is no interactive request channel to write a reply to.
    }

    override suspend fun stopSession(sessionId: String) = withContext(Dispatchers.IO) {
        if (activeSessionId == sessionId) {
            userStopRequested = true
            activeProcess?.destroy()
            delay(500)
            if (activeProcess?.isAlive == true) activeProcess?.destroyForcibly()
            emitFailureOnce(sessionId, "Stopped by user")
        }
    }

    override suspend fun stopActiveSession() {
        activeSessionId?.let { stopSession(it) }
    }

    fun configureProjectRoot(projectId: String, rootPath: String) =
        checkpoints.configureProjectRoot(projectId, rootPath)

    override suspend fun undoLastChanges(projectId: String): Boolean = withContext(Dispatchers.IO) {
        val checkpoint = checkpoints.checkpointDir(projectId)
        val backup = File(checkpoint, "project")
        if (!backup.isDirectory || !File(checkpoint, "changes.json").isFile) return@withContext false
        val workspace = checkpoints.ensureWorkspace(projectId)
        val paths = checkpoints.readChangedPaths(projectId).filterNot(checkpoints::isInternalRuntimePath)
        if (paths.isEmpty()) return@withContext false
        paths.forEach { path ->
            val target = checkpoints.safeWorkspaceFile(workspace, path)
            val original = checkpoints.safeWorkspaceFile(backup, path)
            if (original.isFile) {
                target.parentFile?.mkdirs()
                original.copyTo(target, overwrite = true)
            } else if (target.isFile) {
                target.delete()
            }
        }
        checkpoint.deleteRecursively()
        true
    }

    override suspend fun acceptLastChanges(projectId: String) {
        withContext(Dispatchers.IO) {
            checkpoints.checkpointDir(projectId).deleteRecursively()
        }
    }

    override suspend fun loadPendingChanges(projectId: String): List<ChangeItem> = withContext(Dispatchers.IO) {
        val workspace = checkpoints.ensureWorkspace(projectId)
        val paths = checkpoints.readChangedPaths(projectId).filterNot(checkpoints::isInternalRuntimePath)
        if (paths.isEmpty()) emptyList() else checkpoints.buildChangeDetails(projectId, workspace, paths)
    }

    override suspend fun undoFileChange(projectId: String, path: String): Boolean = withContext(Dispatchers.IO) {
        if (checkpoints.isInternalRuntimePath(path) || path !in checkpoints.readChangedPaths(projectId)) {
            return@withContext false
        }
        val workspace = checkpoints.ensureWorkspace(projectId)
        val backup = File(checkpoints.checkpointDir(projectId), "project")
        val target = checkpoints.safeWorkspaceFile(workspace, path)
        val original = checkpoints.safeWorkspaceFile(backup, path)
        if (original.isFile) {
            target.parentFile?.mkdirs()
            original.copyTo(target, overwrite = true)
        } else if (target.isFile) {
            target.delete()
        }
        checkpoints.removeChangedPath(projectId, path)
        true
    }

    override suspend fun acceptFileChange(projectId: String, path: String): Boolean = withContext(Dispatchers.IO) {
        if (checkpoints.isInternalRuntimePath(path) || path !in checkpoints.readChangedPaths(projectId)) {
            return@withContext false
        }
        val workspace = checkpoints.ensureWorkspace(projectId)
        val backup = File(checkpoints.checkpointDir(projectId), "project")
        val current = checkpoints.safeWorkspaceFile(workspace, path)
        val baseline = checkpoints.safeWorkspaceFile(backup, path)
        if (current.isFile) {
            baseline.parentFile?.mkdirs()
            current.copyTo(baseline, overwrite = true)
        } else if (baseline.isFile) {
            baseline.delete()
        }
        checkpoints.removeChangedPath(projectId, path)
        true
    }

    private suspend fun emitReasoning(sessionId: String, text: String) {
        val now = android.os.SystemClock.elapsedRealtime()
        if (now - lastThinkingUpdateAt < REASONING_THROTTLE_MS && text.length < MAX_REASONING_CHARS) return
        lastThinkingUpdateAt = now
        val summary = sanitizeForDisplay(text).let {
            if (it.length > MAX_REASONING_CHARS) "…" + it.takeLast(MAX_REASONING_CHARS - 1) else it
        }
        if (summary.isBlank()) return
        thinkingBlockId += 1
        eventBus.emit(
            RuntimeEvent.ReasoningSummary(
                sessionId = sessionId,
                summary = summary,
                blockId = thinkingBlockId,
                startsNewBlock = true,
                isFinal = true,
            ),
        )
        pushForegroundProgress(R.string.rt_bridge_thinking)
    }

    private suspend fun emitCompletedOnce(sessionId: String) {
        if (finishedSessions.add(sessionId)) {
            eventBus.emit(RuntimeEvent.SessionCompleted(sessionId))
            finishForegroundRuntime(
                completed = true,
                projectName = activeProjectSlug ?: AppStrings.get(context, R.string.rt_exec_default_project),
                detail = AppStrings.get(context, R.string.rt_bridge_finished, "Kilo Code"),
            )
        }
    }

    private suspend fun emitFailureOnce(sessionId: String, reason: String) {
        if (finishedSessions.add(sessionId)) {
            eventBus.emit(RuntimeEvent.SessionFailed(sessionId, reason))
            if (userStopRequested) {
                cancelForegroundRuntime()
            } else {
                finishForegroundRuntime(
                    completed = false,
                    projectName = activeProjectSlug ?: AppStrings.get(context, R.string.rt_exec_default_project),
                    detail = reason,
                )
            }
        }
    }

    private fun friendlyError(error: Throwable): String {
        val message = error.message.orEmpty()
        return when {
            error is KiloSessionException && message.isNotBlank() -> message
            message.contains("not installed", true) -> message.take(300)
            message.contains("authentication", true) ||
                message.contains("invalid api key", true) ||
                message.contains("401") ||
                message.contains("403") ||
                message.contains("429") -> "The provider rejected the saved API key."
            message.contains("no api key", true) -> message.take(300)
            message.isBlank() -> "Kilo Code could not start."
            else -> message.take(500)
        }
    }

    private fun sanitizeForDisplay(value: String): String = value
        .replace(Regex("sk-[A-Za-z0-9_-]{8,}"), "sk-••••")
        .replace(Regex("(?i)(authorization|api[_-]?key)\\s*[:=]\\s*[^\\s,}]+"), "${'$'}1: ••••")
        .replace(Regex("\\s+"), " ")
        .trim()

    private fun buildContextPrompt(
        currentPrompt: String,
        history: List<ChatMessage>,
        guestWorkspacePath: String,
        projectKind: ProjectKind,
    ): String {
        val priorMessages = history
            .filter { message ->
                (message.fromUser || !message.text.startsWith("Hi! Tell me")) &&
                    !message.text.startsWith("Failed to") &&
                    !message.text.startsWith("Error:") &&
                    !message.text.contains("API Error")
            }
            .dropLast(1)
            .recentWithinCharacterBudget(MAX_CONVERSATION_HISTORY_CHARACTERS)

        val sb = StringBuilder()
        sb.appendLine("<project_workspace>")
        if (projectKind == ProjectKind.QUICK_PROJECT) {
            sb.appendLine("This is a lightweight project workspace at $guestWorkspacePath.")
            sb.appendLine("Respond conversationally, and use terminal or file tools whenever they are useful for the request.")
            sb.appendLine("Keep every file and command inside this project workspace.")
        } else {
            sb.appendLine("The current working directory $guestWorkspacePath is the project root.")
            sb.appendLine("Create and edit project files directly in this directory. Do not create another outer project folder unless the user explicitly asks for one.")
            sb.appendLine("When giving commands to the user, make them runnable from this project root.")
        }
        if (installer.isStackInstalled(DevStack.ANDROID)) {
            sb.appendLine("If this is an Android project, the phone already provides JDK 17, Android SDK 36, ARM64 Build Tools 35.0.0, Gradle 8.14.3, and an offline Maven repository.")
            sb.appendLine("For newly created Android projects, use AGP 8.11.0, Kotlin 1.9.22, compileSdk 36, and Java 17 so the preinstalled offline toolchain can build immediately.")
            sb.appendLine("Use the installed `gradle` command for Android builds; do not ask the user to install Android Studio, an SDK, Gradle, ADB, or Termux.")
        }
        sb.appendLine("For local servers, give a clear start command and never use a kill command that searches its own command text with pgrep, because it can terminate the terminal itself.")
        sb.appendLine("</project_workspace>")
        sb.appendLine()
        if (priorMessages.isEmpty()) {
            sb.appendLine(currentPrompt)
            return sb.toString()
        }
        sb.appendLine("<conversation_history>")
        sb.appendLine("The following is our prior conversation in this project. Continue naturally from where we left off.")
        sb.appendLine()
        for (message in priorMessages) {
            val role = if (message.fromUser) "User" else "Assistant"
            sb.appendLine("$role: ${message.text}")
            if (message.attachments.isNotEmpty()) {
                sb.appendLine("Attached files:")
                message.attachments.forEach { attachment ->
                    sb.appendLine("- ${attachment.displayName}: $guestWorkspacePath/${attachment.relativePath} (${attachment.mimeType})")
                }
            }
            sb.appendLine()
        }
        sb.appendLine("</conversation_history>")
        sb.appendLine()
        sb.appendLine("Now, respond to this new message from the user:")
        sb.appendLine(currentPrompt)
        return sb.toString()
    }

    private fun pushForegroundProgress(@androidx.annotation.StringRes id: Int, vararg args: Any) {
        if (activeSessionId == null) return
        if (android.os.SystemClock.elapsedRealtime() - lastForegroundProgressAt < FOREGROUND_PROGRESS_MIN_INTERVAL_MS) return
        pushForegroundProgress(AppStrings.get(context, id, *args))
    }

    private fun pushForegroundProgress(detailRaw: String) {
        if (activeSessionId == null) return
        val now = android.os.SystemClock.elapsedRealtime()
        if (now - lastForegroundProgressAt < FOREGROUND_PROGRESS_MIN_INTERVAL_MS) return
        lastForegroundProgressAt = now
        val detail = detailRaw.replace(Regex("\\s+"), " ").trim().take(110).lowercase(Locale.ROOT)
            .replaceFirstChar { if (it.isLowerCase()) it.titlecase(Locale.ROOT) else it.toString() }
        val elapsedMs = taskStartedAtElapsedRealtime.takeIf { it > 0 }?.let { now - it } ?: 0L
        val elapsed = if (elapsedMs > 0L) {
            val totalSeconds = elapsedMs / 1_000L
            val hours = totalSeconds / 3_600L
            val minutes = (totalSeconds % 3_600L) / 60L
            val seconds = totalSeconds % 60L
            if (hours > 0) " · %d:%02d:%02d".format(hours, minutes, seconds)
            else " · %d:%02d".format(minutes, seconds)
        } else ""
        runCatching {
            context.startService(
                android.content.Intent(context, RuntimeExecutionService::class.java)
                    .setAction(RuntimeExecutionService.ACTION_PROGRESS)
                    .putExtra(RuntimeExecutionService.EXTRA_PROJECT_NAME, activeProjectSlug)
                    .putExtra(RuntimeExecutionService.EXTRA_DETAIL, detail + elapsed),
            )
        }
    }

    private fun startForegroundRuntime(projectName: String) {
        ContextCompat.startForegroundService(
            context,
            android.content.Intent(context, RuntimeExecutionService::class.java)
                .setAction(RuntimeExecutionService.ACTION_START)
                .putExtra(RuntimeExecutionService.EXTRA_PROJECT_NAME, projectName),
        )
    }

    private fun finishForegroundRuntime(completed: Boolean, projectName: String, detail: String) {
        if (foregroundResultPosted) return
        foregroundResultPosted = true
        runCatching {
            context.startService(
                android.content.Intent(context, RuntimeExecutionService::class.java)
                    .setAction(
                        if (completed) RuntimeExecutionService.ACTION_COMPLETE
                        else RuntimeExecutionService.ACTION_FAILED,
                    )
                    .putExtra(RuntimeExecutionService.EXTRA_PROJECT_NAME, projectName)
                    .putExtra(RuntimeExecutionService.EXTRA_DETAIL, detail),
            )
        }.onFailure { error ->
            Log.w("KiloBridge", "Could not post task result notification", error)
            context.stopService(android.content.Intent(context, RuntimeExecutionService::class.java))
        }
    }

    private fun cancelForegroundRuntime() {
        if (foregroundResultPosted) return
        foregroundResultPosted = true
        runCatching {
            context.startService(
                android.content.Intent(context, RuntimeExecutionService::class.java)
                    .setAction(RuntimeExecutionService.ACTION_CANCELLED),
            )
        }.onFailure {
            context.stopService(android.content.Intent(context, RuntimeExecutionService::class.java))
        }
    }

    private class KiloSessionException(message: String) : IllegalStateException(message)

    private companion object {
        const val KILO_CONFIG_HOST_PATH = "root/.config/kilo/kilo.json"
        const val FOREGROUND_PROGRESS_MIN_INTERVAL_MS = 750L
        const val REASONING_THROTTLE_MS = 400L
        const val MAX_REASONING_CHARS = 2_000
        const val MAX_CONVERSATION_HISTORY_CHARACTERS = 160_000
    }
}
