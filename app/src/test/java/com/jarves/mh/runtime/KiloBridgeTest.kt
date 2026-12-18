package com.jarves.mh.runtime

import com.jarves.mh.model.AgentKind
import com.jarves.mh.model.ChatMessage
import com.jarves.mh.model.ChangeItem
import com.jarves.mh.model.ProviderKind
import com.jarves.mh.model.ProviderProfile
import com.jarves.mh.model.ProjectKind
import com.jarves.mh.model.RuntimeEvent
import com.jarves.mh.model.ToolRequest
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.MutableSharedFlow
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

/** Minimal bridge used only to prove every built-in agent is registered. */
private class NoopBridge : RuntimeBridge {
    override val events: Flow<RuntimeEvent> = MutableSharedFlow()
    override suspend fun startSession(
        projectId: String,
        projectSlug: String,
        projectKind: ProjectKind,
        prompt: String,
        conversationHistory: List<ChatMessage>,
        provider: ProviderProfile,
        selectedSkill: String?,
    ) = "session"
    override suspend fun respondToApproval(request: ToolRequest, approved: Boolean) = Unit
    override suspend fun stopSession(sessionId: String) = Unit
    override suspend fun stopActiveSession() = Unit
    override suspend fun undoLastChanges(projectId: String) = false
    override suspend fun acceptLastChanges(projectId: String) = Unit
    override suspend fun loadPendingChanges(projectId: String): List<ChangeItem> = emptyList()
    override suspend fun undoFileChange(projectId: String, path: String) = false
    override suspend fun acceptFileChange(projectId: String, path: String) = false
}

class KiloBridgeTest {
    @Test
    fun agentKindIsStableAndRegistered() {
        assertEquals(AgentKind.KILO_CODE, AgentKind.fromStored("kilo-code"))
        assertEquals(AgentKind.KILO_CODE, AgentKind.valueOf("KILO_CODE"))
        val registry = AgentRegistry.builtIns(NoopBridge(), NoopBridge(), NoopBridge(), NoopBridge())
        assertTrue(registry.require(AgentKind.KILO_CODE).capabilities.contains(AgentCapability.PROVIDER_PICKER))
        assertEquals("kilo-code", registry.require(AgentKind.KILO_CODE).kind.stableId)
    }

    @Test
    fun kiloUsesBuiltInProvidersForOfficialEndpoints() {
        val anthropic = ProviderProfile(ProviderKind.ANTHROPIC)
        assertEquals("anthropic", KiloConfigBuilder.providerIdFor(anthropic))
        assertEquals("anthropic/claude-sonnet-4-6", KiloConfigBuilder.modelFor(anthropic))
        assertEquals("ANTHROPIC_API_KEY", KiloConfigBuilder.keyEnvFor(ProviderKind.ANTHROPIC))
        assertEquals("OPENROUTER_API_KEY", KiloConfigBuilder.keyEnvFor(ProviderKind.LLM_ROUTER))
        assertEquals("DEEPSEEK_API_KEY", KiloConfigBuilder.keyEnvFor(ProviderKind.DEEPSEEK))
        assertEquals(KiloConfigBuilder.SHARED_KEY_ENV, KiloConfigBuilder.keyEnvFor(ProviderKind.CUSTOM))
        assertFalse(KiloConfigBuilder.needsCustomProvider(anthropic))
    }

    @Test
    fun customGatewayIsDeclaredWithoutPersistingTheSecret() {
        val custom = ProviderProfile(
            ProviderKind.CUSTOM,
            baseUrl = "https://llm.example.com/v1",
            model = "my/model",
            dshApi = "openai-completions",
        )
        assertTrue(KiloConfigBuilder.needsCustomProvider(custom))
        assertEquals("mh-custom/my/model", KiloConfigBuilder.modelFor(custom))
        val config = JSONObject(KiloConfigBuilder.build(custom, emptyMap()))
        val provider = config.getJSONObject("provider").getJSONObject("mh-custom")
        assertEquals("@ai-sdk/openai-compatible", provider.getString("npm"))
        assertEquals("https://llm.example.com/v1", provider.getJSONObject("options").getString("baseURL"))
        assertEquals(KiloConfigBuilder.SHARED_KEY_ENV, provider.getJSONArray("env").getString(0))
        assertTrue(provider.getJSONObject("models").has("my/model"))
        assertFalse(config.toString().contains("sk-"))
    }

    @Test
    fun anthropicGatewayUsesAnthropicProtocolPackage() {
        val kimi = ProviderProfile(ProviderKind.KIMI)
        val config = JSONObject(KiloConfigBuilder.build(kimi, emptyMap()))
        assertEquals(
            "@ai-sdk/anthropic",
            config.getJSONObject("provider").getJSONObject("mh-kimi").getString("npm"),
        )
    }

    @Test
    fun mcpServersAreMergedIntoConfig() {
        val server = JSONObject().put("type", "local").put("command", org.json.JSONArray().put("node"))
        val config = JSONObject(
            KiloConfigBuilder.build(ProviderProfile(ProviderKind.ANTHROPIC), mapOf("tools" to server)),
        )
        assertEquals("local", config.getJSONObject("mcp").getJSONObject("tools").getString("type"))
    }

    @Test
    fun jsonEventParserClassifiesKiloStream() {
        val parser = KiloJsonEventParser()
        assertEquals(
            KiloEvent.Text("hello"),
            parser.parse("""{"type":"text","part":{"type":"text","text":"hello"}}"""),
        )
        assertEquals(
            KiloEvent.Reasoning("thinking"),
            parser.parse("""{"type":"reasoning","part":{"text":"thinking"}}"""),
        )
        assertEquals(
            KiloEvent.Failed("bad key"),
            parser.parse("""{"type":"error","error":"bad key"}"""),
        )
        assertEquals(
            KiloEvent.Failed("quota exceeded"),
            parser.parse("""{"type":"error","error":{"name":"APIError","data":{"message":"quota exceeded"}}}"""),
        )
        assertTrue(parser.parse("""{"type":"step_finish","part":{}}""") is KiloEvent.Ignored)
        assertEquals(
            KiloEvent.Diagnostic("proot warning"),
            parser.parse("proot warning"),
        )
        val tool = parser.parse(
            """{"type":"tool_use","part":{"id":"t1","tool":"bash","state":{"status":"completed","output":"done"}}}""",
        )
        assertTrue(tool is KiloEvent.ToolCompleted)
        assertEquals("done", (tool as KiloEvent.ToolCompleted).summary)
    }
}
