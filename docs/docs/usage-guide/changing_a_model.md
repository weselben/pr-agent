---
title: "Changing a Model"
sidebar_position: 8
---

## Changing a model in PR-Agent

See [here](https://github.com/the-pr-agent/pr-agent/blob/main/pr_agent/algo/__init__.py) for a list of supported models in PR-Agent.
The current default model and fallback tier are defined in the [configuration file](https://github.com/the-pr-agent/pr-agent/blob/main/pr_agent/settings/configuration.toml).
To use different models, edit these fields in that file:

```toml
[config]
model = "..."
fallback_models = ["..."]
```

Keep `fallback_models` different from `model`, or set it to `[]` for no backup model. Listing the
primary model again only runs a failed call on the same model, so each fallback-eligible failure
repeats. A request the provider rejects (a 429, a 5xx answer or a connection error) is already
retried on the same model up to `config.num_retries` times (default 4) before the fallback models
are tried, waiting for the provider's `Retry-After` (up to 30 seconds) or with exponential backoff
between attempts. Set it to `0` to move to the fallback models at once.

`/describe`, `/add_docs`, `/generate_labels`, `/update_changelog`, `/ask`, `/ask_line`, and `/help`
reject responses with
`finish_reason="length"` before publication and use the existing failure and fallback handling.
If every model attempt fails, they do not publish the truncated result. For large-PR `/describe`,
successful chunks can still produce an output with an incomplete-coverage notice when other chunks
fail. If all chunks fail or the final description is truncated, the overall attempt must recover
through a fallback model before publication. Normal completed responses keep the same model-call count;
fallback attempts can increase latency and token cost.

To see which of these models actually handled a given PR, enable `config.output_run_details` (see [Additional configurations](./additional_configurations.md#showing-the-agent-run-details)).
To send small pull requests to a cheaper model, see [Routing small pull requests to a cheaper model](#routing-small-pull-requests-to-a-cheaper-model).

:::note[GoModel gateway prerequisite]
PR-Agent dispatches every model request through the GoModel gateway. Set `gomodel.api_base`
(in `configuration.toml`, `.secrets.toml`, or the `GOMODEL_API_BASE` environment variable)
before any model request can succeed; there is no direct-to-provider fallback. The gateway owns
provider credentials, request translation, token metadata, request logs, and retry ownership, so
provider credentials configured in PR-Agent's own settings are not sent to the provider by
PR-Agent itself.
:::

PR-Agent supports any model reachable through the configured GoModel gateway, including
OpenAI-compatible and Anthropic-compatible endpoints the gateway routes to. Model IDs follow the
gateway's naming, for example `openai/<provider-model-id>` for OpenAI-compatible endpoints and
`anthropic/<provider-model-id>` for Anthropic-compatible endpoints:

```toml
[config]
model = "openai/<provider-model-id>"
fallback_models = []
custom_model_max_tokens = 32000 # set this when the model is not in PR-Agent's token-limit table

[gomodel] # gateway endpoint and credentials, in .secrets.toml
api_base = "https://gateway.example.com"
api_key = "..."
```

The gateway endpoint must support the API protocol and request features PR-Agent uses, and the
gateway account must have access to the routed provider. Provider-specific endpoint URLs and keys
configured under `[openai]` or `[anthropic]` in PR-Agent settings are not used by the default
handler; configure them in the gateway's own provider configuration instead.
If no reliable model limit can be resolved, set `config.custom_model_max_tokens` to
the endpoint's supported input limit. Official OpenRouter routes can also use
[model context discovery](#openrouter-model-context-discovery).

:::note[Model-specific environment variables]
Provider environment variables (for example `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`) must be
present in the gateway's own environment or provider configuration. PR-Agent does not forward
them to the provider, so failing to configure them in the gateway results in the provider
rejecting the request.
:::

:::warning[Credential isolation boundary]
PR-Agent captures request settings per handler, and the gateway owns provider credentials.
Deployment-owned gateway secret managers are outside PR-Agent's request-isolation boundary; their
credentials are not snapshotted by PR-Agent. Keep gateway-side environment and routing state
stable while requests run, and use separate gateway accounts or workspaces when workloads require
different credential sources.

Routing and authentication are configured in the gateway, not in process-wide PR-Agent globals.
Use `gomodel.api_base` for the endpoint and `gomodel.extra_headers` for request headers.
:::

### OpenAI Flex Processing

To reduce costs for non-urgent/background tasks, enable Flex Processing:

```toml
[gomodel]
extra_body='{"service_tier": "flex"}'
```

See [OpenAI Flex Processing docs](https://platform.openai.com/docs/guides/flex-processing) for details.

### Chat template options

For OpenAI-compatible endpoints that accept `chat_template_kwargs`, such as a
[vLLM deployment serving Qwen](https://docs.vllm.ai/en/latest/features/reasoning_outputs/),
pass a JSON object through the existing global option:

```toml
[gomodel]
extra_body='{"chat_template_kwargs": {"enable_thinking": false}}'
```

PR-Agent sends this object in the request body and preserves generated OpenRouter
routing, reasoning, and request-attribution fields. The setting applies to every
configured model, including fallback models, so use it only when all selected
endpoints support the field. Existing `service_tier` and `processing_mode` options
can be included in the same JSON object.

An endpoint that accepts `thinking_token_budget`, such as vLLM, can limit the reasoning tokens of a model:

```toml
[gomodel]
extra_body='{"thinking_token_budget": 4000}'
```

PR-Agent also sends this field to fallback models.

### Azure

To use Azure, set in your `.secrets.toml` (working from CLI), or in the GitHub `Settings > Secrets and variables` (working from GitHub App or GitHub Action):

```toml
[openai]
key = "" # your azure api key
api_type = "azure"
api_version = '2023-05-15'  # Check Azure documentation for the current API version
api_base = ""  # The base URL for your Azure OpenAI resource. e.g. "https://<your resource name>.openai.azure.com"
deployment_id = ""  # The deployment name you chose when you deployed the engine
```

and set in your configuration file:

```toml
[config]
model="" # the OpenAI model you've deployed on Azure (e.g. gpt-4o)
fallback_models=["..."]
```

Azure AD authentication needs the `azure` extra (`pip install "pr-agent[azure]"`). To use Azure AD (Entra id) based authentication set in your `.secrets.toml` (working from CLI), or in the GitHub `Settings > Secrets and variables` (working from GitHub App or GitHub Action):

```toml
[azure_ad]
client_id = ""  # Your Azure AD application client ID
client_secret = ""  # Your Azure AD application client secret
tenant_id = ""  # Your Azure AD tenant ID
api_base = ""  # Your Azure OpenAI service base URL (e.g., https://openai.xyz.com/)
```

The request-local Azure OIDC bridge captures `AZURE_CLIENT_ID`, `AZURE_TENANT_ID`, `AZURE_AUTHORITY_HOST`, `AZURE_SCOPE`, and competing `AZURE_CLIENT_SECRET` / `AZURE_USERNAME` / `AZURE_PASSWORD` settings when the handler is initialized. It preserves native authentication precedence while binding companion credentials and their cache identity to the captured authority; an absent authority uses the Azure public-cloud default, while an empty authority is rejected for companion credentials. The gateway routes Azure requests with its own credential handling; PR-Agent's request-local capture covers only the companion credentials listed above. Keep those sources scoped to the intended workload identity, or use separate gateway identities for distinct workloads.

For Azure routes the gateway applies the captured companion settings consistently across chat and responses paths. Configure complete client-secret or username/password companion credentials; managed identity, certificate, and default credential-chain discovery are not request-isolated and are intentionally unsupported through the companion bridge.

Passing custom headers to the underlying LLM Model API can be done through `gomodel.extra_headers`.

```toml
[gomodel]
extra_headers='{"projectId": "<authorized projectId >"}' #The value of this setting should be a JSON string representing the desired headers, a ValueError is thrown otherwise.
```

This enables users to pass authorization tokens or API keys, when routing requests through an API management gateway.

Requests route through the configured gateway, so provider headers are configured with `gomodel.extra_headers` (or the `GOMODEL.EXTRA_HEADERS` environment value) rather than process-wide handler globals.

### Ollama

You can run models locally through either [VLLM](https://docs.vllm.ai/en/latest/) or [Ollama](https://docs.ollama.com/)

E.g. to use a new model locally via Ollama, set in `.secrets.toml` or in a configuration file:

```toml
[config]
model = "ollama/qwen3.8:27b"
fallback_models=[]
reasoning_effort = "none" # disable thinking for this example
additional_reasoning_effort_models = ["ollama/qwen3.8:27b"]
custom_model_max_tokens=32768 # match the Ollama server's effective context window
duplicate_prompt_examples=true # will duplicate the examples in the prompt, to help the model to generate structured output

[ollama]
api_base = "http://localhost:11434" # or whatever port you're running Ollama on
```

Ollama's context window may be too small for PR-Agent prompts and pull-request diffs. Set `OLLAMA_CONTEXT_LENGTH` to suit your model and available memory. For the [`qwen3.8:27b` tag](https://ollama.com/library/qwen3.8:27b) used above, start the server with `OLLAMA_CONTEXT_LENGTH=32768 ollama serve` to match the example's 32K budget rather than assuming the tag's full 256K context is available. [Ollama's context-length guide](https://docs.ollama.com/context-length) recommends at least 64K for coding and agent workloads when the model and available memory allow it.

Verify the effective context with `ollama ps` and set `custom_model_max_tokens` no higher than that context or the model's supported limit.

Qwen3.8 enables thinking by default. The example explicitly registers the tagged model for `reasoning_effort` forwarding when the gateway has no matching metadata; `"none"` maps to Ollama's [`think: false`](https://docs.ollama.com/capabilities/thinking). If you enable thinking, allow additional time and output-token headroom.

:::note[Evaluating local and hosted models]
PR-Agent can use many AI models, but complex code analysis requires reliable instruction following,
structured output, and sufficient context for the prompts and pull-request diffs.

Earlier PR-Agent testing found that the local models tested were better suited to experimentation
and learning (particularly the `ask` command) than to production-level code analysis. These findings
reflect the models available at the time (January 2025), not every newer model or deployment.

For production workflows, use a model that has demonstrated reliable results on your workload.
Hosted commercial models such as GPT-5, Claude Sonnet, and Gemini are established options. Before
using a local model in production, evaluate it on representative pull requests with the intended
PR-Agent commands. Check the quality and correctness of findings, structured-output reliability,
effective context budget, and latency. Local deployment also requires sufficient memory and compute;
model size, quantization, and serving configuration can affect the results.
:::

### Hugging Face

To use a model deployed with Hugging Face Inference Endpoints, such as [Gemma 4 12B IT](https://huggingface.co/google/gemma-4-12B-it), set:

```toml
[config] # in configuration.toml
model = "huggingface/google/gemma-4-12B-it"
fallback_models=[]
reasoning_effort = "none" # avoid requesting thinking when forwarded
custom_model_max_tokens=32768 # example; use your deployed endpoint's supported input-token limit

[huggingface] # in .secrets.toml
key = "..." # your Hugging Face API key
api_base = "..." # the base URL for your Hugging Face inference endpoint
```

Deploy the selected model first (see the [verified Inference Endpoints deployment recipe](https://endpoints.huggingface.co/new/google/gemma-4-12B-it)), accept its access terms if required, and adjust `custom_model_max_tokens` to the endpoint's supported input-token limit, not its total context window.

Gemma 4's [vLLM reasoning mode](https://docs.vllm.ai/en/latest/features/reasoning_outputs/) is opt-in by default. PR-Agent only forwards `reasoning_effort` when reasoning support is recognized or explicitly configured; `"none"` avoids enabling thinking if the parameter is forwarded.

(you can obtain a Hugging Face access token from [here](https://huggingface.co/settings/tokens))

### Replicate

To use Llama 3 with Replicate, for example, set:

```toml
[config] # in configuration.toml
model = "replicate/meta/meta-llama-3-8b-instruct"
fallback_models=[]
custom_model_max_tokens=8000 # Set an explicit limit when the gateway has no metadata for this model.
[replicate] # in .secrets.toml
key = "..."
```

(you can obtain a Replicate API token from [here](https://replicate.com/account/api-tokens))

Also, review the [.secrets_template.toml](https://github.com/the-pr-agent/pr-agent/blob/main/pr_agent/settings/.secrets_template.toml) file for instructions on how to set keys for other models.

### Groq

To use a [GroqCloud model](https://console.groq.com/docs/models), prefix its model ID with `groq/`:

```toml
[config] # in configuration.toml
model = "groq/openai/gpt-oss-120b"
fallback_models = []
[groq] # in .secrets.toml
key = "..." # your Groq API key
```

(you can obtain a Groq key from [here](https://console.groq.com/keys))

### SambaNova

To use an available model on SambaCloud, set:

```toml
[config] # in configuration.toml
model = "sambanova/<model-id>"
fallback_models = []
[sambanova] # in .secrets.toml
key = "..." # your SambaNova api key
```

Replace `<model-id>` with an available chat model ID from the [SambaCloud model catalog](https://docs.sambanova.ai/docs/en/models/sambacloud-models), keeping the `sambanova/` prefix. If the gateway cannot resolve the model's input-token limit, set `config.custom_model_max_tokens` to its verified positive input-token limit. The empty fallback list disables fallback models; if you configure any, use models available through their respective providers and configure the required credentials and endpoints. You can obtain a SambaNova key from [here](https://cloud.sambanova.ai/apis).

### xAI

To use xAI's models with PR-Agent, set:

```toml
[config] # in configuration.toml
model = "xai/grok-4.6"
fallback_models = [] # or any other model as fallback

[xai] # in .secrets.toml
key = "..." # your xAI API key
```

You can obtain an xAI API key from [xAI's console](https://console.x.ai/) by creating an account and navigating to the developer settings page.

Grok 4.5 and Grok 4.6 are registered with a 500K token context window (`xai/grok-4.5`, `xai/grok-4.5-latest`, `xai/grok-build-latest`, `xai/grok-4.6`, `openrouter/x-ai/grok-4.5`, `openrouter/x-ai/grok-4.6`). xAI publishes `grok-4.5-latest` and `grok-build-latest` aliases for Grok 4.5; Grok 4.6 currently has no published alias.

Grok 4.5 and Grok 4.6 are always-on reasoning models and honor `config.reasoning_effort` (`low`, `medium`, `high`; `"xhigh"` is supported on Grok 4.6 and later). PR-Agent sends `medium` by default; set `"high"` to restore xAI's native default. This setting is global, so changing it also affects other registered reasoning models. Unsupported values are clamped to the closest accepted level (`none`/`minimal` → `"low"`; `"max"`/`"xhigh"` on Grok 4.5 → `"high"`; `"max"` on Grok 4.6 → `"xhigh"`).

OpenRouter routes (`openrouter/x-ai/grok-4.5`, `openrouter/x-ai/grok-4.6`) apply the same clamping after the OpenRouter effort value is resolved but before the none-versus-budget decision. An explicit `openrouter.reasoning_effort` overrides the global effort; a positive `openrouter.reasoning_max_tokens` remains budget-only and suppresses effort, including a clamped `"none"` value. Routing suffixes such as `:nitro` require `custom_model_max_tokens` because token lookup currently uses exact model IDs.

### Vertex AI

Vertex AI needs the `google` extra (`pip install "pr-agent[google]"`). To use Gemini 3.8 Flash on Google's Vertex AI platform, set:

```toml
[config] # in configuration.toml
model = "vertex_ai/gemini-3.8-flash"
fallback_models=[]
no_temperature_models=["gemini-3.8-flash"] # Omit temperature for this model.

[vertexai] # in .secrets.toml
vertex_project = "my-google-cloud-project"
vertex_location = "global"
```

Your [application default credentials](https://cloud.google.com/docs/authentication/application-default-credentials) will be used for authentication so there is no need to set explicit credentials in most environments.

If you do want to set explicit credentials, then you can use the `GOOGLE_APPLICATION_CREDENTIALS` environment variable set to a path to a json credentials file.

Each handler captures the selected Cloud SDK ADC file and its resource project configuration, including `CLOUDSDK_CONFIG`, the active named configuration, and `CLOUDSDK_CORE_PROJECT`. Later changes apply to new handlers, not existing ones. The quota project remains separate from the resource project. When no ADC file exists at initialization, the handler retains managed-runtime discovery rather than adopting a file created later.

AWS-backed Vertex workload identity federation captures environment credentials and region per handler. Different captured identities use separate credential caches even when they share the same WIF configuration; identical snapshots can reuse a cache entry. Metadata-backed credentials continue refreshing through the captured metadata source.

Vertex external-account credentials with an executable source are intentionally unsupported, including when `GOOGLE_EXTERNAL_ACCOUNT_ALLOW_EXECUTABLES=1`. The helper and its cached output can change identity after a handler captures its configuration, so Vertex requests reject this source before using it for authentication. Use a non-executable credential source configured for the intended identity instead; normal credential refresh remains enabled for supported sources.

### Google AI Studio

To use [Google AI Studio](https://aistudio.google.com/) models, set the relevant models in the configuration section of the configuration file:

```toml
[config] # in configuration.toml
model="gemini/gemini-3.8-flash"
fallback_models=[]

[google_ai_studio] # in .secrets.toml
gemini_api_key = "..."
```

If you don't want to set the API key in the .secrets.toml file, you can set the `GOOGLE_AI_STUDIO.GEMINI_API_KEY` environment variable.

Gemini 4 Argon (`gemini/gemini-4-argon`, `vertex_ai/gemini-4-argon`) accepts the `config.reasoning_effort` levels `low`, `medium`, and `high`; `minimal` is normalized to `low` and `xhigh`/`max` are normalized to `high` before the request is sent. Gemini 4 Hydrogen (`gemini/gemini-4-hydrogen`, `vertex_ai/gemini-4-hydrogen`) accepts `low`, `medium`, `high`, and `xhigh`; `minimal` is normalized to `low` and `max` is normalized to `xhigh`. Both share a 1,048,576-token context window across input and output.

### Anthropic

To use Anthropic models, set the relevant models in the configuration section of the configuration file:

```toml
[config]
model="anthropic/claude-opus-5"
fallback_models=[]
```

And also set the api key in the .secrets.toml file:

```toml
[anthropic]
KEY = "..."
```

See the [Anthropic API documentation](https://docs.anthropic.com/) for the environment variables required for Anthropic, and configure them in the gateway's own environment.

### Amazon Bedrock

To use Amazon Bedrock and its foundational models, add the below configuration:

```toml
[config] # in configuration.toml
model="bedrock/us.anthropic.claude-sonnet-4-6"
fallback_models=[]

[aws]
AWS_ACCESS_KEY_ID="..."
AWS_SECRET_ACCESS_KEY="..."
AWS_REGION_NAME="us-east-1"
```

This example uses the US cross-region inference profile for [Claude Sonnet 4.6](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-4-6.html). Enable model access and allow invocation of the profile and its destination foundation models as shown below.

You can also use the new Meta Llama 4 models available on Amazon Bedrock:

```toml
[config] # in configuration.toml
model="bedrock/us.meta.llama4-scout-17b-instruct-v1:0"
fallback_models=["bedrock/us.meta.llama4-maverick-17b-instruct-v1:0"]
```

Kimi K3 is also available on Amazon Bedrock:

```toml
[config] # in configuration.toml
model="bedrock/moonshotai.kimi-k3"
fallback_models=["bedrock/us.moonshotai.kimi-k3"]
```

Use the bare `bedrock/moonshotai.kimi-k3` id where it's directly available, the `us.` cross-region
prefix to route across US regions, or the `global.` prefix to let Bedrock route across all
supported regions. To call it through the Bedrock Converse API instead of the classic runtime,
prefix the model id with `bedrock/converse/`, e.g. `bedrock/converse/us.moonshotai.kimi-k3`.

Grok 4.3 is available through Amazon Bedrock Mantle rather than the classic Bedrock runtime:

```toml
[config] # in configuration.toml
model="bedrock_mantle/xai.grok-4.3"
fallback_models=[]
```

Bedrock Mantle uses the same AWS credential sources, but its IAM permissions differ from the classic runtime. See
the [AWS Mantle inference permissions](https://docs.aws.amazon.com/bedrock/latest/userguide/inference.html).

#### Using IAM Role Credentials (Recommended on AWS Compute)

When running PR-Agent on AWS infrastructure (EC2, ECS/Fargate, EKS with IRSA, Lambda, or any self-hosted GitHub Actions runner on AWS), the instance or task already has an IAM role attached. You can use those ambient credentials directly instead of storing long-lived static keys.

Set `AWS_USE_IMDS=true` in the environment. PR-Agent will resolve credentials via boto3's standard provider chain, which handles all AWS compute contexts transparently:

| Compute context | Mechanism |
|---|---|
| EC2 instance with IAM role | IMDSv2 (169.254.169.254) |
| ECS / Fargate task role | Task metadata endpoint |
| EKS pod with IRSA | Web identity token + STS |
| Lambda function | Runtime-injected credentials |

Credential discovery runs during handler initialization. Before each eligible SigV4 request, refresh through the
same boto3 credentials object runs in a background thread. Non-AWS and bearer-authenticated requests do not trigger
this refresh. PR-Agent captures the request-local snapshot without writing credentials into the process-wide gateway state
environment. Constructor discovery and credential-file fingerprinting remain synchronous.

AWS calls using this provider chain remain serialized within a handler, including any static-credential retry.
Cancelling a request does not stop an already-running boto3 refresh, but its result cannot overwrite the handler's
credentials or static-fallback decision. A separate lock serializes SDK refreshes, including cancelled callers'
unfinished work. Refresh uses the event loop's shared default executor: blocked operations and workers waiting for
the SDK lock after repeated cancellations can delay unrelated executor work and process shutdown. No service-wide
worker quota or additional SDK timeout is introduced.

The same opt-in is required for other boto3 provider-chain sources, including `AWS_PROFILE` and shared credentials
files. Deployment-wide `AWS_PROFILE_NAME` and `AWS_ROLE_NAME` selectors are not supported because they can override
request-local credentials; unset them and use `AWS_USE_IMDS=true` instead.

When upgrading from implicit credential-chain discovery, set `AWS_USE_IMDS=true` explicitly. Without this
opt-in, PR-Agent only uses complete static credentials from settings or environment credentials captured when the
handler is initialized; it does not discover a role or profile at request time.

For classic Bedrock, a supported model ARN supplies the request region ahead of environment/settings regions, including during static-credential retries. Converse also uses a captured application inference profile ARN from the gateway's provider routing, or a region/model path when no profile is mapped; Invoke does not derive its region from the separate `model_id`. Otherwise, without `AWS_USE_IMDS=true`, set `aws.AWS_REGION_NAME`, `AWS_REGION_NAME`, `AWS_REGION`, or `AWS_DEFAULT_REGION`. Complete environment credentials alone do not enable region discovery from boto3 profiles or a default region. Static credentials in `[aws]` still require `AWS_REGION_NAME`.

For Bedrock Mantle without IMDS or complete static credentials, the region comes from `BEDROCK_MANTLE_REGION`, `AWS_REGION_NAME`, `aws.AWS_REGION_NAME`, or `AWS_REGION`, then defaults to `us-east-1`; `AWS_DEFAULT_REGION` alone does not change that default. A `BEDROCK_MANTLE_API_BASE` on the standard host `https://bedrock-mantle.<region>.api.aws` supplies the region and overrides these sources; a custom endpoint host does not. Complete static credentials and opted-in boto3 discovery retain the AWS region policy described above.

Without `AWS_USE_IMDS=true`, environment authentication follows the `AWS_SESSION_TOKEN` selection. The legacy `AWS_SECURITY_TOKEN` alias is recognized only by the opted-in boto3 chain, which prefers it over `AWS_SESSION_TOKEN` when both are nonempty.

Bedrock bearer tokens must come from captured credentials rather than process-wide fallback, and `AWS_BEARER_TOKEN_BEDROCK` must be unset for `sagemaker_chat` and `sagemaker_nova` routes.

When resolving credentials through profiles with `AWS_USE_IMDS=true`, PR-Agent does not execute
`credential_process` in the selected profile or its `source_profile` chain. If such a process is configured,
PR-Agent uses complete static credentials from `[aws]` (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, and
`AWS_REGION_NAME`, plus `AWS_SESSION_TOKEN` when required) instead; without them, credential resolution fails.
This restriction does not apply when using complete environment credentials captured at handler initialization.

Workload token files selected by `AWS_WEB_IDENTITY_TOKEN_FILE`, profile `web_identity_token_file`, or
`AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE` must be controlled by the deployment, not switched between tenants.
PR-Agent retains native token reload and credential refresh from the selected source; it does not freeze token
contents or detect a different identity replacing the contents at the same path. Use separately controlled
credential sources and appropriate process/container isolation for distinct workload identities, or supply
explicit request-local credentials. Request-local configuration is not an isolation boundary against arbitrary
code running in the same process.

Minimal GitHub Actions step for review only (no AWS secret keys required):

```yaml
- uses: the-pr-agent/pr-agent@main
  env:
    GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
    AWS_USE_IMDS: "true"
    CONFIG__MODEL: "bedrock/us.anthropic.claude-sonnet-4-6"
    CONFIG__FALLBACK_MODELS: "[]"
    GITHUB_ACTION_CONFIG__AUTO_DESCRIBE: "false"
    GITHUB_ACTION_CONFIG__AUTO_IMPROVE: "false"
    # AWS_REGION_NAME: us-east-1  # optional if the instance metadata provides it
```

The IAM role must have `bedrock:InvokeModel` permission on the inference profile and its destination foundation models. For the US profile invoked from `us-east-1`, replace `123456789012` with your AWS account ID:

```json
{
  "Effect": "Allow",
  "Action": "bedrock:InvokeModel",
  "Resource": [
    "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.anthropic.claude-sonnet-4-6",
    "arn:aws:bedrock:us-east-1::foundation-model/anthropic.claude-sonnet-4-6",
    "arn:aws:bedrock:us-east-2::foundation-model/anthropic.claude-sonnet-4-6",
    "arn:aws:bedrock:us-west-2::foundation-model/anthropic.claude-sonnet-4-6"
  ]
}
```

If you also configure static keys in `[aws]`, they serve as an automatic fallback when ambient credentials cannot be resolved or a SigV4 call using the opted-in provider chain raises an authentication or permission error. Transient service errors, timeouts, and rate limits keep the ambient credentials for the normal retry path. This applies to Bedrock, Bedrock Mantle, and SageMaker routes, using only the static credentials captured by the handler.

#### Custom Inference Profiles

To invoke an [application inference profile](https://docs.aws.amazon.com/bedrock/latest/userguide/cost-mgmt-application-inference-profiles.html) with a classic `bedrock/` model (for cost allocation tags and other configuration settings), set `model_id` to the profile ARN in your configuration:

```toml
[config] # in configuration.toml
model="bedrock/us.anthropic.claude-sonnet-4-6"
fallback_models=[]

[aws]
AWS_ACCESS_KEY_ID="..."
AWS_SECRET_ACCESS_KEY="..."
AWS_REGION_NAME="..."
```

Route classic `bedrock/` calls to an application inference profile by mapping the model to the
profile ARN in the GoModel gateway's provider configuration. Profile-based routing applies only
to classic `bedrock/` calls made through the `bedrock-runtime` APIs; for cost allocation with the
Mantle Chat Completions and Responses APIs, use [Amazon Bedrock Projects](https://docs.aws.amazon.com/bedrock/latest/userguide/cost-mgmt-projects.html).

The profile is sent only with requests for the model set in `config.model`. Models in `config.fallback_models` do not use it, so a fallback is never routed to the primary model's inference profile.

To give a fallback its own application inference profile, map it by exact model name in the gateway's provider configuration, with the primary model's profile still applying to `config.model` when it has no explicit entry. A model that has no mapping gets no profile.

##### Prompt caching and run cost with an ARN

Prompt caching and run-cost estimation identify the model by name, so an opaque application
inference profile ARN needs extra configuration:

- Add the ARN to `claude_adaptive_thinking_models_override` (or
  `claude_extended_thinking_models_override` for extended thinking) so PR-Agent treats it as
  Claude and forwards `cache_control_injection_points`. See [Claude 5 thinking with an
  application inference profile ARN](#claude-5-thinking-with-an-application-inference-profile-arn).
- Map the ARN to a priced model id in the gateway's pricing metadata, so run cost is estimated
  instead of reported as unavailable.

#### Claude 5 thinking with an application inference profile ARN

Claude Sonnet 5 on Bedrock is invoked through an inference profile rather than a direct
foundation-model id. When that profile is an application inference profile, its ARN is an
opaque value that carries no model name. Add that ARN to
`claude_adaptive_thinking_models_override` so PR-Agent and the gateway both treat it as an
adaptive-thinking model:

Use the ARN as the model id and repeat that exact value in the override:

```toml
[config] # in configuration.toml
model = "bedrock/converse/arn:aws:bedrock:eu-central-1:<account-id>:application-inference-profile/<profile-id>"
enable_claude_adaptive_thinking = true
claude_adaptive_thinking_models_override = [
    "bedrock/converse/arn:aws:bedrock:eu-central-1:<account-id>:application-inference-profile/<profile-id>"
]
```

The override is additive, so named Claude models in the same fallback chain continue to use
built-in detection. PR-Agent also registers each override with the gateway, preventing stale metadata from
converting the adaptive payload to the legacy `budget_tokens` shape that Bedrock rejects.

ARNs only need the override when the suffix is opaque. An ARN that embeds the model family,
for example `...:inference-profile/us.anthropic.claude-sonnet-5`, normalises to a string the
adaptive regex already matches.

#### Using a Custom VPC Endpoint (PrivateLink)

To route Bedrock traffic through a VPC interface endpoint instead of the public `bedrock-runtime` endpoint, set `AWS_BEDROCK_RUNTIME_ENDPOINT` either as an environment variable or in `[aws]`:

```toml
[aws]
AWS_BEDROCK_RUNTIME_ENDPOINT="https://bedrock-runtime.us-east-1.amazonaws.com"
```

#### Guardrails

See the [Amazon Bedrock documentation](https://docs.aws.amazon.com/bedrock/) for the environment variables required for Amazon Bedrock, and configure them in the gateway's own environment.

### DeepSeek

To use deepseek-v4 model with DeepSeek, for example, set:

```toml
[config] # in configuration.toml
model = "deepseek/deepseek-v4-pro"
fallback_models=["deepseek/deepseek-v4-flash"]
```

and fill up your key

```toml
[deepseek] # in .secrets.toml
key = "..."
```

(you can obtain a deepseek-v4 key from [here](https://platform.deepseek.com/api_keys))

### CompactifAI

To use [CompactifAI](https://docs.compactif.ai/), select a model with the gateway's
`compactifai/` prefix, for example:

```toml
[config] # in configuration.toml
model = "compactifai/glm-5-3"
fallback_models = ["compactifai/glm-5-2"]
reasoning_effort = "high"
additional_reasoning_effort_models = ["compactifai/glm-5-3", "compactifai/glm-5-2"]
```

Set `config.custom_model_max_tokens` to a positive limit for PR-Agent's
context-window budgeting, within the verified limits of your CompactifAI
deployment. This is required until the selected model's input limit is available
in PR-Agent's registry or the gateway's model metadata.
CompactifAI's public model pages do not currently specify those limits.

PR-Agent also caps the effective budget with `config.max_model_tokens`. To use a
larger verified budget, raise both `config.custom_model_max_tokens` and
`config.max_model_tokens` as needed; the effective limit is the smaller value.

This budgeting limit is not the amount of space available for the changed-code diff.
PR-Agent reserves output tokens and subtracts fixed prompt tokens before fitting
the diff, so its usable capacity is lower. Account for these reservations when
choosing your verified limits.

Provide your API key in `.secrets.toml`:

```toml
[compactifai]
key = "..."
```

Alternatively, set `COMPACTIFAI__KEY` in PR-Agent or `COMPACTIFAI_API_KEY` in the gateway's environment
environment variable. The configured key takes precedence over the native
environment variable. The gateway routes CompactifAI requests to `https://api.compactif.ai/v1` automatically;
no OpenAI API key or endpoint override is required.

Other [available models](https://docs.compactif.ai/models/) include
`compactifai/quasar-438b`. When selecting it, include that model ID in
`config.additional_reasoning_effort_models` as well. The explicit list enables
reasoning when the gateway's metadata does not yet recognize these models.
Use `"high"`, which is supported by GLM-5.2, GLM-5.3 and Quasar-438B; PR-Agent's
default `"medium"` is not a supported effort for these models. See the
[GLM-5.3](https://docs.compactif.ai/models/glm_5_3/),
[GLM-5.2](https://docs.compactif.ai/models/glm_5_2/) and
[Quasar-438B](https://docs.compactif.ai/models/quasar_438b/) documentation.

### GLM (Z.AI)

To use GLM models with Z.AI (Zhipu), for example, set:

```toml
[config] # in configuration.toml
model = "zai/glm-5.2"
fallback_models=[]
```

and fill up your key

```toml
[zai] # in .secrets.toml
key = "..."
```

(you can obtain a Z.AI API key from [here](https://z.ai/))

### Kimi (Moonshot)

To use Kimi models with Moonshot, for example, set:

```toml
[config] # in configuration.toml
model = "moonshot/kimi-k3"
fallback_models=[]
```

and fill up your key

```toml
[moonshot] # in .secrets.toml
key = "..."
```

(you can obtain a Moonshot API key from [here](https://platform.moonshot.ai/))

If you are on the China endpoint instead, add `api_base = "https://api.moonshot.cn/v1"` under `[moonshot]`.

### Qwen (DashScope)

To use Qwen models with Alibaba DashScope, for example, set:

```toml
[config] # in configuration.toml
model = "dashscope/qwen3.8-max"
fallback_models=[]
```

and fill up your key

```toml
[dashscope] # in .secrets.toml
key = "..."
```

(you can obtain a DashScope API key from [here](https://dashscope.console.aliyun.com/))

### Xiaomi MiMo

To use Xiaomi MiMo models, for example, set:

```toml
[config] # in configuration.toml
model = "xiaomi_mimo/mimo-v2.5"
fallback_models=[]
```

and fill up your key

```toml
[xiaomi_mimo] # in .secrets.toml
key = "..."
```

(you can obtain a Xiaomi MiMo API key from [here](https://platform.xiaomimimo.com/#/docs))

### OpenCode Go

To use models from an [OpenCode Go](https://opencode.ai/docs/console/go/) subscription, for example, set:

```toml
[config] # in configuration.toml
model = "opencode_go/deepseek-v4.1-flash"
fallback_models=[]

[gomodel] # in configuration.toml
add_session_id_to_requests = true
```

OpenCode Go rejects requests without an `x-opencode-session` header (`MissingSessionID`). `add_session_id_to_requests` sends one per PR, see [Grouping requests by PR](./additional_configurations.md#grouping-requests-by-pr). To use a fixed session instead, set `extra_headers='{"x-opencode-session": "<session id>"}'` in the `[gomodel]` section.

and fill up your key

```toml
[opencode_go] # in .secrets.toml
key = "..."
```

You can also set the `OPENCODE_API_KEY` (or `OPENCODE_GO_API_KEY`) environment variable instead.

:::note[Reasoning models can stall on OpenCode Go]
On large PRs, `deepseek-v4.1-flash` and `deepseek-v4-pro` have been seen streaming reasoning for over 10 minutes without returning an answer, so the request ends in a gateway timeout. Using a different model such as `opencode_go/glm-5.3-flash`, or setting `reasoning_effort = "none"` in the `[config]` section, avoids it.
:::

### DeepInfra

To use DeepSeek model with DeepInfra, for example, set:

```toml
[config] # in configuration.toml
model = "deepinfra/deepseek-ai/DeepSeek-R1-Distill-Llama-70B"
fallback_models = ["deepinfra/deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"]
[deepinfra] # in .secrets.toml
key = "..." # your DeepInfra api key
```

(you can obtain a DeepInfra key from [here](https://deepinfra.com/dash/api_keys))

### Mistral

To use models like Mistral or Codestral with Mistral, for example, set:

```toml
[config] # in configuration.toml
model = "mistral/mistral-small-latest"
fallback_models = ["mistral/mistral-medium-latest"]
[mistral] # in .secrets.toml
key = "..." # your Mistral api key
```

(you can obtain a Mistral key from [here](https://console.mistral.ai/api-keys))

### Codestral

To use Codestral model with Codestral, for example, set:

```toml
[config] # in configuration.toml
model = "codestral/codestral-latest"
fallback_models = []
[codestral] # in .secrets.toml
key = "..." # your Codestral api key
```

(you can obtain a Codestral key from [here](https://console.mistral.ai/codestral))

### Databricks

To use a model hosted on Databricks (e.g. an Azure Databricks serving endpoint), set:

```toml
[config] # in configuration.toml
model = "databricks/<endpoint-name>"
fallback_models = []
[databricks] # in .secrets.toml
api_key = "..." # your Databricks personal access token (PAT)
api_base = "https://adb-xxxx.azuredatabricks.net/serving-endpoints" # your workspace serving-endpoints URL
```

Replace `<endpoint-name>` with the name of an available chat model serving endpoint in your workspace. For Databricks-hosted models, consult the model catalog for your cloud ([Azure](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/foundation-model-apis/supported-models), [AWS](https://docs.databricks.com/aws/en/machine-learning/foundation-model-apis/supported-models), or [Google Cloud](https://docs.databricks.com/gcp/en/machine-learning/foundation-model-apis/supported-models)) and confirm that the model can be queried through a serving endpoint in your workspace. If the gateway cannot resolve the endpoint's input-token limit, set `config.custom_model_max_tokens` to its verified positive input-token limit. See the [Databricks serving endpoint documentation](https://docs.databricks.com/aws/en/machine-learning/foundation-model-apis/supported-models) for details.

The configured PAT and endpoint are captured per handler. When both `DATABRICKS_CLIENT_ID` and `DATABRICKS_CLIENT_SECRET` are set, the gateway performs an OAuth M2M exchange even if a PAT is supplied. An exchange failure can abort the request; after a successful exchange, the supplied PAT replaces the OAuth token in the final Authorization header. Without OAuth M2M credentials or a PAT, optional Databricks SDK authentication remains available. These deployment-owned credentials and profile selection are not request-isolated. Do not change those sources between tenants in a shared process; use request-specific PATs with OAuth M2M credentials unset, or separate processes for distinct workload identities.

### Openrouter

To use model from Openrouter, for example, set:

```toml
[config] # in configuration.toml
model="openrouter/anthropic/claude-sonnet-5"
fallback_models=["openrouter/deepseek/deepseek-chat"]
custom_model_max_tokens=20000

[openrouter]  # in .secrets.toml or passed an environment variable openrouter__key
key = "..." # your openrouter api key
```

(you can obtain an Openrouter API key from [here](https://openrouter.ai/settings/keys))

OpenRouter's router models can be selected directly without setting `custom_model_max_tokens`:

```toml
[config]
model = "openrouter/auto"
fallback_models = ["openrouter/free"]
```

PR-Agent also registers `openrouter/fusion` and `openrouter/pareto-code`. Provider routing, reasoning, and output-cap
settings are optional for all four router models; omit them to use OpenRouter's defaults. See OpenRouter's documentation
for the [Auto](https://openrouter.ai/docs/guides/routing/routers/auto-router),
[Free](https://openrouter.ai/docs/guides/routing/routers/free-router),
[Fusion](https://openrouter.ai/docs/guides/routing/routers/fusion-router), and
[Pareto](https://openrouter.ai/docs/guides/routing/routers/pareto-router) routers.

#### OpenRouter model context discovery

The handler can fill context-window metadata gaps on its captured
official OpenRouter global route. Existing built-in, custom, alias and SDK limits
take precedence; positive SDK limits are not corrected. Gateways, unproven routes
and custom handler subclasses keep their existing behavior.

**Network requests:** If no positive limit is resolved, PR-Agent makes an anonymous
GET to OpenRouter's [public single-model endpoint](https://openrouter.ai/docs/api_reference/models).
It sends no inference keys or custom headers, follows no redirects, and is limited
to five seconds and one MiB. Completed lookups are reused within a command, not across commands.

**How to opt out:** Gateway-side offline configuration disables this public lookup.
A verified positive `config.custom_model_max_tokens` avoids metadata lookup.
The gateway's cost-map source configuration does not disable public discovery.
`config.max_model_tokens` caps a resolved window but cannot supply a missing one.
`/help` ignores this cap when fitting documentation.

**Limits and failures:** If other sources fail and no API record matches the exact
model ID, set a verified positive `config.custom_model_max_tokens`. Suffixes such as
`:nitro` or `:floor` are not stripped to inherit a base model's window.

Transport failures, HTTP 408/429/5xx and preparation timeouts try configured fallback
models; without a working fallback, the command fails.

`context_length` is the total window, not an independent input ceiling or a backend
guarantee. Output headroom is reserved separately.

With OpenRouter-routed model IDs through the gateway, native-looking IDs such as
`openai/...` may need OpenRouter metadata or a verified custom limit rather than
native-provider SDK fallback. Offline mode does not restore that fallback.

Programmatic callers can await `pr_agent.algo.token_budget.prepare_model_token_limits(handler, model)`
before using `handler.get_model_token_limits(model)` or a handler-backed `AttemptTokenBudget`.
The standalone `get_max_tokens(model)` does not use the handler cache.

#### Openrouter provider routing, reasoning and output cap

For `openrouter/...` models you can optionally restrict which upstream providers Openrouter uses, control reasoning, and cap the completion length. All keys live in the `[openrouter]` section of `configuration.toml`. Reasoning-capable models are those the gateway's reasoning metadata flags over the model id and its provider-prefixed/`xai/`-forms (plus `gemini/`/`vertex_ai/` for documented Gemini 4 `openrouter/google/...` models), the maintained Grok registry, or `config.additional_reasoning_effort_models`; they inherit `config.reasoning_effort` unless an Openrouter-specific effort or token budget is set.

```toml
[openrouter]
# Uncomment and adjust the keys you need; unset keys keep Openrouter's defaults.
# provider_only = ["z-ai"]             # hard allowlist of upstream providers; empty = default routing
# provider_order = ["z-ai", "novita"]  # preferred order instead of an allowlist; ignored when provider_only is set
# allow_fallbacks = true               # when provider_order is set, allow routing beyond the list
# reasoning_effort = "low"             # override global effort: "none", "minimal", "low", "medium", "high", "xhigh" or "max"
# reasoning_max_tokens = 2048          # explicit budget; ignored only when final effort remains "none"
# max_tokens = 16000                   # hard cap on completion tokens for the request
```

`provider_only` and `reasoning_effort = "none"` are useful to pin a specific provider and to bound the cost of reasoning models. Because Openrouter treats effort and token budgets as mutually exclusive, an explicit Openrouter-specific `"none"` keeps reasoning disabled when the model supports disabling it. Grok 4.5/4.6, Gemini 3.7/3.8 Flash, Gemini 4 Argon/Hydrogen, and the GPT-6 models whose pages omit `"none"` (GPT-6 Astra and GPT-6.1 Sol) clamp it to `"low"` before precedence is applied, so a positive budget wins for those models. For Gemini 3.7/3.8 Flash and Gemini 4 Argon, `"xhigh"` and `"max"` are clamped to `"high"`, and for Gemini 4 Hydrogen `"max"` is clamped to `"xhigh"`; explicit Openrouter `"minimal"` remains unchanged for Gemini. Otherwise a positive `reasoning_max_tokens` value takes precedence over the global effort and other Openrouter-specific values. Invalid Openrouter-specific effort values are warned about and treated as unset, so registered reasoning models fall back to `config.reasoning_effort`. After model-specific clamps, Openrouter normalizes any remaining `"max"` to `"xhigh"` in this path for gateway compatibility. Supported effort values vary by model. For models not covered by these clamps, do not assume `"none"` disables reasoning; check the selected model and provider's support. For Anthropic models using a reasoning budget, set the effective output `max_tokens` higher than `reasoning_max_tokens` so the final answer has output headroom. See the Openrouter [provider routing](https://openrouter.ai/docs/guides/routing/provider-selection) and [reasoning tokens](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) docs.

### GitHub Copilot

Models under an active GitHub Copilot subscription are available through the gateway's `github_copilot` provider, which authenticates as your GitHub identity rather than with a dedicated API key:

```toml
[config]
model = "github_copilot/<model-id>"
fallback_models = []
```

Replace `<model-id>` with a model ID supported by your gateway's GitHub Copilot provider and available for your [Copilot plan and model policies](https://docs.github.com/en/copilot/reference/ai-models/supported-models). Optionally list other available `github_copilot/` model IDs in `fallback_models`.

The GitHub identity behind the model needs an active Copilot subscription. The gateway resolves token budgets for models with known metadata automatically, so `custom_model_max_tokens` is not required for those models. PR-Agent still caps the effective window at `config.max_model_tokens`; raise that setting only if it is below the selected model's supported input limit.

Authentication uses the gateway's GitHub Copilot provider flow:

The gateway's provider reads a pre-seeded GitHub access token (with `GITHUB_COPILOT_TOKEN_DIR` and `GITHUB_COPILOT_ACCESS_TOKEN_FILE` controlling its location) and refreshes the Copilot API key against `https://api.github.com/copilot_internal/v2/token`. Seed that token in the gateway's environment before the job runs; an interactive device-code fallback does not suit unattended runners.

Whether Copilot's terms permit this programmatic use is a question for GitHub rather than a guarantee this project can make, so confirm before relying on the route.

### Custom models

If the relevant model doesn't appear [here](https://github.com/the-pr-agent/pr-agent/blob/main/pr_agent/algo/__init__.py), you can still use it as a custom model:

1. Set the model name in the configuration file:

   ```toml
   [config]
   model="custom_model_name"
   fallback_models=[]
   ```

2. Set the model or endpoint's supported input-token limit (replace the example value below):

   ```toml
   [config]
   custom_model_max_tokens = 32000 # example; use the model or endpoint's supported input-token limit
   ```

3. Configure the model's provider credentials and routing in the GoModel gateway, including any provider-specific environment variables it needs.

4. Most reasoning models do not support chat-style inputs (`system` and `user` messages) or temperature settings.
   To bypass chat templates and temperature controls, set `config.custom_reasoning_model = true` in your configuration file.

### GoModel

PR-Agent sends all model inference requests through GoModel. Configure the gateway endpoint once, then
set `config.model` to a provider/model ID registered with GoModel. Provider credentials, including
Gemini API keys, stay in GoModel; PR-Agent sends only its GoModel gateway key.

```toml
[config]
model = "gemini/<model-id>"
fallback_models = []

[gomodel]
api_base = "https://your-gomodel-host.example"
api_key = "<your-gomodel-gateway-key>"
```

Store `api_key` in `.secrets.toml` or set `GOMODEL_API_KEY` when the gateway requires authentication.
Set `GOMODEL_API_BASE` to provide the endpoint through the environment instead of TOML. The endpoint
is required for every model request, including `openai/...`, `anthropic/...`, and `gemini/...` models.
Set provider credentials and routing in GoModel. Existing `gomodel/<model-id>` settings are accepted;
PR-Agent strips that legacy prefix before sending the model ID to the gateway.

GoModel gateway request logs can group calls by PR when session tagging is enabled. These settings are
host-owned and cannot be changed by repository configuration:

```toml
[gomodel]
add_session_id_to_requests = true
force_streaming = false
turn_off_message_logging = false # PR-Agent application logs; GoModel gateway logs have their own policy
```

When moving an existing configuration, rename the old LiteLLM options to their GoModel keys as follows:

| Existing key | GoModel key |
| --- | --- |
| `litellm.extra_headers` | `gomodel.extra_headers` |
| `litellm.extra_body` | `gomodel.extra_body` |
| `litellm.add_session_id_to_requests` | `gomodel.add_session_id_to_requests` |
| `litellm.turn_off_message_logging` | `gomodel.turn_off_message_logging` |
| `litellm.cache_control_injection_points` | `gomodel.cache_control_injection_points` |
| `litellm.force_streaming_custom_llm_provider` and `litellm.force_streaming_api_base_substrings` | `gomodel.force_streaming` |

`config.num_retries` remains PR-Agent's retry count for rejected requests. GoModel's upstream provider
retry policy is configured at the gateway; GoModel does not accept a per-request retry override.

## Dedicated parameters

### OpenAI models

```toml
[config]
reasoning_effort = "medium" # "none", "minimal", "low", "medium", "high", "xhigh", "max"
```

With the OpenAI models that support reasoning effort (eg: gpt-6-luna), you can specify its reasoning effort via `config` section. The default value is `medium`. You can change it to any supported value based on your usage. Available values depend on the model and provider. Where the gateway marks minimal unsupported for a GPT-5 model, PR-Agent sends low instead. For native OpenAI GPT-6 requests, PR-Agent maps `minimal` to `low` for all supported GPT-6 models. It also maps `none` to `low` for GPT-6.1 Sol; GPT-6 Luna and GPT-6.1 Terra accept `none`.

For a model served through an OpenAI-compatible endpoint that the gateway does not recognize as reasoning-capable, add its ID to `config.additional_reasoning_effort_models`. For known models support is decided by the gateway's reasoning metadata plus the maintained Grok registry (Grok ids resolve through their `xai/` prefix) with Claude models left out of the metadata path (their reasoning comes from the dedicated extended/adaptive thinking settings; an explicit entry in the list above still applies to them). Config IDs match exactly or through any provider prefix (e.g. `"deepseek-v4-flash-0731"` matches `"openai/deepseek-v4-flash-0731"`). When the gateway does not recognize the model, PR-Agent sets `allowed_openai_params = ["reasoning_effort"]` so the parameter reaches the endpoint. Note the default `"medium"` may be rejected by providers that accept a different subset (e.g. `"none"/"low"/"high"/"max"`); adding a custom model ID surfaces that provider-side error instead of silently dropping the setting.

For GPT-6 Sol, Luna, or GPT-6.1 Sol hosted outside OpenAI, Azure, or OpenRouter under the same
model ID, add the ID to this list to explicitly enable `reasoning_effort`.

To use [GPT-6 Sol](https://developers.openai.com/api/docs/models/gpt-6-sol) or
[GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna):

```toml
[config]
model = "gpt-6-sol" # or "gpt-6-luna"
reasoning_effort = "medium" # "none", "low", "medium", "high", "xhigh", "max"
```

For recognized native Sol-tier GPT-6 IDs on OpenAI, Azure, and OpenRouter routes,
PR-Agent omits temperature.
GPT-6 Sol and GPT-6 Luna accept `none`: OpenAI routes pass it through unchanged, Azure routes
preserve it, and OpenRouter maps it to disabled reasoning.
GPT-6.1 Sol omits `none` from its supported levels, so PR-Agent clamps it to `low` instead; see
its own section below.
All three map `max` to `xhigh` on Azure and OpenRouter, and the legacy `minimal` setting is
mapped to `low`.
Each has a 1,050,000-token context window, a 922,000-token input ceiling,
and support up to 128,000 output tokens. PR-Agent also applies `config.max_model_tokens` unless
a command bypasses that configured cap, as `/help` does; the native input ceiling still applies.
The existing Chat Completions path is used for PR-Agent's
text requests. For GPT-6 Sol and Luna, OpenAI requires the Responses API for built-in tools and
function calling with reasoning; Chat Completions function calling is limited to
`reasoning_effort = "none"`.

Unrecognized OpenRouter `_thinking` variants, such as `_thinking:batch` or `_thinking:free`,
keep their literal IDs without native GPT-6 temperature or effort normalization.
Add the full ID to `config.additional_reasoning_effort_models` to explicitly enable reasoning.
For unregistered literal IDs, prompt budgeting requires usable gateway metadata or
`config.custom_model_max_tokens`.
For bare Sol-tier GPT-6 IDs on non-native custom providers, a positive `config.custom_model_max_tokens`
takes precedence over the native registry value.

To use [GPT-6.1 Sol](https://developers.openai.com/api/docs/models/gpt-6.1-sol):

```toml
[config]
model = "gpt-6.1-sol"
reasoning_effort = "medium" # "low", "medium", "high", "xhigh", "max"
```

GPT-6.1 Sol shares the routing above: same temperature handling, same `max`/`minimal` mapping,
and the same 1,050,000-token context window, 922,000-token input ceiling, and 128,000-token
output limit. Its model page lists `low`, `medium` (default), `high`, `xhigh`, and `max` only,
so `none` is **not** supported and PR-Agent clamps a configured `none` to `low`.
For `config.reasoning_effort`, this covers the OpenAI, Azure, Azure AI, aiohttp
and OpenRouter routes. On OpenRouter, it also applies to an explicit
`openrouter.reasoning_effort = "none"`; a positive `openrouter.reasoning_max_tokens`
then takes precedence.

On a non-native custom provider the ID is treated as an unknown model: nothing is sent unless
you list it in `config.additional_reasoning_effort_models`, and if you do, the configured
effort is forwarded verbatim. Register it only for an endpoint that accepts this model's full
effort set.

Its model page also requires the Responses API for tool calling and describes Chat Completions
as supported without tool calling, so unlike GPT-6 Sol and Luna this model has no Chat
Completions tool-calling path at any effort.

[GPT-6.1 Terra](https://developers.openai.com/api/docs/models/gpt-6.1-terra) uses `model = "gpt-6.1-terra"` and shares Sol's native token limits.
For custom gateways (including Ollama), set `config.custom_model_max_tokens` to the actual deployment limit unless the gateway has exact-model metadata; custom OpenRouter and Azure-compatible gateways require an explicit limit.

To use [GPT-6 Astra](https://developers.openai.com/api/docs/models/gpt-6-astra):

```toml
[config]
model = "gpt-6-astra"
reasoning_effort = "medium" # "low", "medium", "high", "xhigh", "max"
```

PR-Agent omits temperature for GPT-6 Astra and maps `none` or `minimal` reasoning effort to `low`.
Its 1,050,000-token context window remains subject to `config.max_model_tokens`.
The existing Chat Completions path is used; access depends on your OpenAI account.

To use [GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra):

```toml
[config]
model = "gpt-6.3-astra"
reasoning_effort = "medium" # "low", "medium", "high", "xhigh", "max"
```

GPT-6.3 Astra is handled like GPT-6 Astra: no temperature, and `none` or `minimal` reasoning effort becomes `low`.
Its 1,050,000-token context window and 922,000-token input ceiling remain subject to `config.max_model_tokens`.
The gateway's model map does not list it yet, so PR-Agent routes the bare id to OpenAI, sends `xhigh` through `extra_body`, and cannot price its calls; the run details report the cost as unavailable.

### Anthropic models

PR-Agent registers existing Claude Sonnet 4.6, Opus 4.6, and Fable 5.2 aliases with a 1,000,000-token context window. `config.max_model_tokens` still caps the usable prompt budget unless a command explicitly bypasses that cap.

```toml
[config]
enable_claude_extended_thinking = false # Set to true to enable extended thinking feature
extended_thinking_budget_tokens = 2048
extended_thinking_max_output_tokens = 4096
```

By default, PR-Agent applies the extended-thinking payload only to a built-in list of Claude models
(see `CLAUDE_EXTENDED_THINKING_MODELS` in `pr_agent/algo/__init__.py`). If you use a newer or custom
Claude model that is not in that list, you can override it:

```toml
[config]
claude_extended_thinking_models_override = ["anthropic/claude-my-new-model"]
```

When `claude_extended_thinking_models_override` is non-empty, it fully replaces the built-in list, so
include every model that should receive extended thinking. Leave it empty (the default) to use the
built-in defaults.

:::note[Only models that accept a thinking budget are supported]
PR-Agent enables extended thinking through the manual
`thinking={"type": "enabled", "budget_tokens": ...}` request. Adaptive-only Claude models
(e.g. Opus 4.7/4.8, Opus 5/5.5, Sonnet 5/5.5, Haiku 5.5, Fable 5, Fable 5.1/5.2) reject `budget_tokens`, so they are
intentionally excluded from the built-in defaults. If you add one to
`claude_extended_thinking_models_override` anyway, PR-Agent skips the extended-thinking payload
for it and logs a warning rather than sending a request the provider would reject — use
`enable_claude_adaptive_thinking` for those models instead.
:::

Both thinking gates only fire when the model id itself is recognizable: an opaque id such as a
Bedrock application inference profile ARN matches neither gate, and PR-Agent logs a warning
instead of silently sending nothing. See [Claude 5 thinking with an application inference
profile ARN](#claude-5-thinking-with-an-application-inference-profile-arn).

## Output token limit

```toml
[config]
max_output_tokens = 0 # 0 = unset (default)
```

By default PR-Agent does not send an output token limit on model calls, so the
provider's own default applies. On some providers that default is low — for example, AWS Bedrock
(Converse API) can cap Claude reasoning models at 4096 output tokens, and since reasoning tokens
count against that budget, the visible answer can come back empty or truncated. Set
`config.max_output_tokens` to a positive value (e.g. `16000`) to send it to the model as
`max_completion_tokens` for native OpenAI/Azure GPT-6 models and recognized Astra IDs,
including bare Astra IDs on custom providers. OpenRouter Astra uses this parameter only
without a routing suffix or with `:nitro`/`:floor`. Other routes use `max_tokens`, and
the `azure_text` and `text-completion-openai` routes always use `max_tokens`.
Use a value supported by the selected model. GPT-6 Astra, Sol, Luna, and GPT-6.1 Sol support
at most 128,000 output tokens, including reasoning tokens.
PR-Agent does not automatically clamp this setting to the model's output limit.
Values below 4096 are raised to 4096, and non-numeric or negative values are ignored; both log a warning.
When Claude extended thinking is enabled, `extended_thinking_max_output_tokens` takes precedence.
For models with small context windows, keep in mind that prompt and completion tokens share the
model's context window: size `config.max_model_tokens` so the packed prompt leaves room for the
configured output limit.

## Routing small pull requests to a cheaper model

Without routing, regular-model calls use `config.model`, however small the pull request. In this example,
the first rule selects Luna for smaller pull requests; the second selects Sol for larger ones.
`config.fallback_models` still apply after the selected primary:

```toml
[model_routing]
enable = true

[[model_routing.rules]]
max_hunks = 3
max_patch_chars = 10000
model = "gpt-6-luna"

[[model_routing.rules]]
max_hunks = 15
max_files = 6
model = "gpt-6.1-sol"
```

Rules are checked in order, and the first one whose limits the pull request fits selects the primary model for
the call. A pull request that fits no rule uses `config.model`. Size is measured by the number of diff hunks
(`max_hunks`) and changed files (`max_files`) left after the `[ignore]` rules. Every git provider reports both,
and neither depends on a model's tokenizer, so a threshold means the same thing whichever model it selects.

A rule can also set `max_patch_chars`, an inclusive ceiling on the sum of Python character counts in the supplied
patch strings. All limits named by a rule must match. This can distinguish a long single-line change from a
short change with the same file and hunk counts. Headers and line endings count too: LF is one character,
CRLF is two, and a combining character counts separately from its base character.

If any file has a missing or non-string patch, or its content could not be fetched, the character count is
unknown. Rules with `max_patch_chars` are then skipped; later rules without it can still match. An explicit
empty patch counts as zero. An incomplete head file alone does not invalidate its supplied patch string.
The limit measures the text the provider supplies, including any normalization or undetectable clipping;
it does not measure tokens, complete files, or a guaranteed complete diff. Rules without this field keep
using their existing file and hunk limits.

The retry chain starts as `[config.model] + config.fallback_models`, with a deployment paired to each model.
A matched rule replaces the first pair. If the routed `(model, deployment)` pair also appears among the
configured fallbacks, the effective chain removes duplicate pairs while preserving their order and adds
the displaced configured primary pair at the end, unless it is already present. This avoids retrying the
same endpoint while retaining the configured primary in this collision case. For example, with
`config.model = "gpt-6.1-sol"`, no deployment configured, and the first rule above:

| `config.fallback_models` | retry order if earlier attempts fail |
| --- | --- |
| `["gpt-6-luna"]` | `gpt-6-luna`, `gpt-6.1-sol` |
| `["gpt-6-luna", "other-model"]` | `gpt-6-luna`, `other-model`, `gpt-6.1-sol` |

The first successful attempt returns immediately; later entries are attempted only after fallback-eligible
failures. An empty fallback list adds no backup, and a noncolliding route still replaces the primary without
adding it back. The same model with distinct deployment IDs is treated as distinct endpoints. `/review`
uses this effective chain to recover failed chunks without rerunning successful chunks. Its defensive
uniqueness checks remain: repeated complete pairs in unchanged, noncolliding or unrouted chains can still
disable chunk recovery; those chains are not deduplicated by this routing-specific repair.

Routing applies only to calls that ask for the regular model: `/review` (which `/improve` runs), `/generate_labels` and
`/add_docs`. Commands that already use `config.model_weak` (`/describe`, `/ask`, `/update_changelog`) are left
alone, and `config.model_reasoning` is no longer used by any command, since `/improve` and its self-reflection call were folded into `/review`. With `config.output_run_details`
enabled, the run details show which model a routed pull request ended up on.

:::note[Azure deployments]
An Azure deployment is tied to one model, so when `openai.deployment_id` is set each rule also needs its own
`deployment_id`. A rule without one is skipped with a warning and the next rule is tried.
:::
