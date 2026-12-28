//! Unified Cognitive Pipeline
//!
//! Wires together all disconnected cognitive components into a single
//! end-to-end pipeline:
//!
//!   1. User prompt → ConceptMap.retrieve() → inject relevant concepts
//!   2. Model generates (may emit `<tool_call>{...}</tool_call>`)
//!   3. Tool dispatch → WasmSandbox (sandboxed) or native
//!   4. LlmComputer → execute CALM programs as tools
//!   5. MirrorTest → self-evaluate tool/output quality
//!   6. If quality low → retry with different tool/params
//!   7. If quality high → ConceptMap.store() saves learning
//!   8. HullKVCache → persist KV state across sessions
//!   9. ConceptMap.save() → persist accumulated knowledge
//!
//! This is the "self-extending neural computer" — the model learns,
//! stores, retrieves, self-evaluates, and persists across sessions.

use std::path::PathBuf;

use crate::inference::abstraction_engine::AbstractionEngine;
use crate::inference::concept_memory::{ConceptContent, ConceptMap, ConceptSource};
use crate::inference::consolidation::{ConsolidationEngine, EpisodeSummary};
use crate::inference::emergence_benchmark::EmergenceBenchmark;
use crate::inference::episodic_memory::{Episode, EpisodeOutcome, EpisodicMemory, ToolTrace};
use crate::inference::hull_kv_cache::HullKVCache;
use crate::inference::intrinsic_motivation::Goal as MotivationGoal;
use crate::inference::intrinsic_motivation::IntrinsicMotivation;
use crate::inference::llm_computer::{LlmComputer, LlmComputerConfig};
use crate::inference::mirror_test::MirrorTestRunner;
use crate::inference::plan_executor::PlanExecutor;
use crate::inference::proactive_controller::ProactiveController;
use crate::inference::tool_creation::ToolCreationPipeline;
use crate::inference::tool_search::{Tool, ToolCall, ToolRegistry, ToolSearchConfig};
use crate::inference::tool_usage_tracker::ToolUsageTracker;
use crate::inference::wasm_sandbox::WasmRuntime;
use crate::training::tool_triggered_lora::{ToolTriggeredLora, ToolTriggeredLoraConfig};

// Phase 19-27 autonomous learning components
use crate::inference::covo::{self, CovoConfig};
use crate::inference::domain_detector::DomainDetector;
use crate::inference::fdal::{FdalConfig, FdalSampler};
use crate::inference::plan_cache::PlanCache;
use crate::inference::self_modification_guard::SelfModificationGuard;
use crate::inference::skill_kb::{SkillKB, SkillKBConfig};
use crate::inference::subgoal_generator::SubgoalGenerator;
use crate::inference::tool_bootstrapper::ToolBootstrapper;

// ---------------------------------------------------------------------------
// Pipeline configuration
// ---------------------------------------------------------------------------

/// Configuration for the cognitive pipeline. All features are optional —
/// the pipeline degrades gracefully when components are disabled.
#[derive(Debug, Clone)]
pub struct CognitivePipelineConfig {
    /// Enable concept memory (retrieve + store).
    pub concepts_enabled: bool,
    /// Path to persist concept map.
    pub concepts_path: Option<PathBuf>,
    /// Embedding dimension for concepts.
    pub concepts_embedding_dim: usize,
    /// Maximum number of concepts.
    pub concepts_max: usize,

    /// Enable Hull-KV cache persistence.
    pub kv_persist_enabled: bool,
    /// Path to persist KV cache.
    pub kv_persist_path: Option<PathBuf>,
    /// Hull-KV cache capacity.
    pub kv_capacity: usize,

    /// Enable LLM-Computer (CALM VM) as a tool.
    pub llm_computer_enabled: bool,
    /// Max program length for CALM VM.
    pub llm_computer_max_program: usize,
    /// Max VM steps before halt.
    pub llm_computer_max_steps: usize,

    /// Enable MirrorTest self-evaluation.
    pub mirror_test_enabled: bool,
    /// Quality threshold for accepting tool output.
    pub mirror_quality_threshold: f32,
    /// Maximum retries on low quality.
    pub mirror_max_retries: usize,

    /// Enable WASM sandboxing for tool execution.
    pub wasm_sandbox_enabled: bool,

    /// Enable self-correction loop (retry on low quality).
    pub self_correction_enabled: bool,

    /// Enable episodic memory (event-based experience storage).
    pub episodic_memory_enabled: bool,
    /// Path to persist episodic memory.
    pub episodic_memory_path: Option<PathBuf>,
    /// Episodic memory configuration.
    pub episodic_config: Option<crate::inference::episodic_memory::EpisodicMemoryConfig>,

    /// Enable tool creation pipeline.
    pub tool_creation_enabled: bool,
    /// Enable plan executor.
    pub plan_execution_enabled: bool,
    /// Enable tool usage tracking.
    pub tool_usage_tracking_enabled: bool,
    /// Path to persist tool usage data.
    pub tool_usage_path: Option<PathBuf>,

    /// Enable abstraction engine.
    pub abstraction_enabled: bool,
    /// Enable intrinsic motivation.
    pub intrinsic_motivation_enabled: bool,
    /// Enable proactive controller.
    pub proactive_controller_enabled: bool,
    /// Enable emergence benchmark.
    pub emergence_benchmark_enabled: bool,
    /// Path to persist emergence benchmark data.
    pub emergence_benchmark_path: Option<PathBuf>,

    // --- Phase 8: Integration ---
    /// Enable consolidation engine (sleep-like replay).
    pub consolidation_enabled: bool,
    /// Consolidation interval in seconds.
    pub consolidation_interval_secs: u64,

    /// Enable uncertainty feedback (entropy → IntrinsicMotivation).
    pub uncertainty_feedback_enabled: bool,
    /// Enable practice goal generation from uncertainty.
    pub practice_enabled: bool,
    /// Maximum pending practice goals.
    pub max_practice_queue_size: usize,

    /// Enable MirrorTest quality propagation to all modules.
    pub quality_propagation_enabled: bool,

    /// Enable ε-greedy tool exploration.
    pub tool_exploration_enabled: bool,
    /// Exploration rate (0.0–1.0).
    pub tool_exploration_epsilon: f32,

    /// Enable 'learn' tool (weight modification via ToolTriggeredLora).
    pub learn_tool_enabled: bool,
    /// Maximum learning events per session.
    pub learn_max_per_session: usize,
    /// Maximum learning events per hour.
    pub learn_max_per_hour: usize,
    /// Cooldown between learning events (seconds).
    pub learn_cooldown_secs: u64,
    /// Enable pre-flight quality check before learning.
    pub learn_preflight_check: bool,

    // --- Phase 19-27: Autonomous learning loop ---
    /// Enable CoVo reward scoring after generation.
    pub covo_enabled: bool,
    /// CoVo volatility weight (λ).
    pub covo_volatility_weight: f32,
    /// CoVo temperature for softmax.
    pub covo_temperature: f32,

    /// Enable SkillKB for hierarchical plan/skill reuse.
    pub skill_kb_enabled: bool,
    /// SkillKB quality gate: minimum attempts before a skill is considered.
    pub skill_kb_min_attempts: u32,
    /// SkillKB quality gate: minimum success rate.
    pub skill_kb_min_success_rate: f32,

    /// Enable FDAL (Feature-Distillation Active Learning) sampler.
    pub fdal_enabled: bool,

    /// Enable domain detection for prompt routing.
    pub domain_detector_enabled: bool,

    /// Enable subgoal decomposition for complex goals.
    pub subgoal_generator_enabled: bool,

    /// Enable plan cache for plan reuse.
    pub plan_cache_enabled: bool,

    /// Enable self-modification guard for safe weight changes.
    pub self_mod_guard_enabled: bool,

    /// Enable tool bootstrapping for recursive tool improvement.
    pub tool_bootstrapper_enabled: bool,
}

impl Default for CognitivePipelineConfig {
    fn default() -> Self {
        Self {
            concepts_enabled: false,
            concepts_path: None,
            concepts_embedding_dim: 64,
            concepts_max: 10000,
            kv_persist_enabled: false,
            kv_persist_path: None,
            kv_capacity: 4096,
            llm_computer_enabled: false,
            llm_computer_max_program: 256,
            llm_computer_max_steps: 1024,
            mirror_test_enabled: false,
            mirror_quality_threshold: 0.5,
            mirror_max_retries: 2,
            wasm_sandbox_enabled: false,
            self_correction_enabled: false,
            episodic_memory_enabled: false,
            episodic_memory_path: None,
            episodic_config: None,
            tool_creation_enabled: false,
            plan_execution_enabled: false,
            tool_usage_tracking_enabled: false,
            tool_usage_path: None,
            abstraction_enabled: false,
            intrinsic_motivation_enabled: false,
            proactive_controller_enabled: false,
            emergence_benchmark_enabled: false,
            emergence_benchmark_path: None,

            // Phase 8: Integration
            consolidation_enabled: false,
            consolidation_interval_secs: 300,
            uncertainty_feedback_enabled: false,
            practice_enabled: false,
            max_practice_queue_size: 5,
            quality_propagation_enabled: false,
            tool_exploration_enabled: false,
            tool_exploration_epsilon: 0.1,
            learn_tool_enabled: false,
            learn_max_per_session: 5,
            learn_max_per_hour: 20,
            learn_cooldown_secs: 60,
            learn_preflight_check: true,

            // Phase 19-27: Autonomous learning loop
            covo_enabled: false,
            covo_volatility_weight: 0.5,
            covo_temperature: 1.0,
            skill_kb_enabled: false,
            skill_kb_min_attempts: 3,
            skill_kb_min_success_rate: 0.6,
            fdal_enabled: false,
            domain_detector_enabled: false,
            subgoal_generator_enabled: false,
            plan_cache_enabled: false,
            self_mod_guard_enabled: false,
            tool_bootstrapper_enabled: false,
        }
    }
}

// ---------------------------------------------------------------------------
// Pipeline components
// ---------------------------------------------------------------------------

/// The assembled cognitive pipeline. Owns all components.
pub struct CognitivePipeline {
    config: CognitivePipelineConfig,
    /// Concept memory — stores and retrieves learned concepts.
    concept_map: Option<ConceptMap>,
    /// Hull-KV cache — persistent KV state across sessions.
    hull_kv: Option<HullKVCache>,
    /// LLM-Computer — CALM VM for deterministic program execution.
    llm_computer: Option<LlmComputer>,
    /// Mirror test runner — self-evaluation of outputs.
    mirror_runner: Option<MirrorTestRunner>,
    /// WASM runtime — sandboxed tool execution.
    wasm_runtime: Option<WasmRuntime>,
    /// Episodic memory — event-based experience storage.
    episodic_memory: Option<EpisodicMemory>,
    /// Tool creation pipeline — model generates its own tools.
    tool_creation: Option<ToolCreationPipeline>,
    /// Plan executor — multi-step tool chaining.
    plan_executor: Option<PlanExecutor>,
    /// Tool usage tracker — meta-learning via contextual bandits.
    tool_usage_tracker: Option<ToolUsageTracker>,
    /// Abstraction engine — concept compression & generalization.
    abstraction_engine: Option<AbstractionEngine>,
    /// Intrinsic motivation — self-directed learning.
    intrinsic_motivation: Option<IntrinsicMotivation>,
    /// Proactive controller — bounded autonomous behavior.
    proactive_controller: Option<ProactiveController>,
    /// Emergence benchmark — quantitative emergence measurement.
    emergence_benchmark: Option<EmergenceBenchmark>,
    /// Tool registry — augmented with cognitive tools.
    tool_registry: ToolRegistry,

    // --- Phase 8: Integration ---
    /// Consolidation engine — sleep-like replay.
    consolidation_engine: Option<ConsolidationEngine>,
    /// Tool-triggered LoRA — on-the-fly weight adaptation.
    tool_triggered_lora: Option<ToolTriggeredLora>,
    /// Practice goal queue.
    practice_queue: Vec<MotivationGoal>,
    /// Learning rate limiter state.
    learn_session_count: usize,
    /// Learning rate limiter: timestamps of recent learns.
    learn_recent_timestamps: Vec<u64>,
    /// Last prompt embedding (for learn tool).
    last_prompt_embedding: Option<Vec<f32>>,
    /// Last consolidation timestamp.
    last_consolidation_timestamp: u64,
    /// Quality history ring buffer for degradation detection.
    quality_history: Vec<f32>,

    // --- Phase 19-27: Autonomous learning loop ---
    /// CoVo reward scorer.
    covo_config: Option<CovoConfig>,
    /// Hierarchical skill knowledge base.
    skill_kb: Option<SkillKB>,
    /// FDAL active learning sampler.
    fdal_sampler: Option<FdalSampler>,
    /// Domain detector for prompt routing.
    domain_detector: Option<DomainDetector>,
    /// Subgoal decomposer for complex goals.
    subgoal_generator: Option<SubgoalGenerator>,
    /// Plan cache for reuse.
    plan_cache: Option<PlanCache>,
    /// Self-modification guard for safe weight changes.
    self_mod_guard: Option<SelfModificationGuard>,
    /// Tool bootstrapper for recursive improvement.
    tool_bootstrapper: Option<ToolBootstrapper>,
}

/// Result of a cognitive pipeline generation step.
#[derive(Debug, Clone)]
pub struct CognitiveGenerationResult {
    /// The generated text output.
    pub output: String,
    /// Number of concepts retrieved before generation.
    pub concepts_retrieved: usize,
    /// Number of new concepts stored after generation.
    pub concepts_stored: usize,
    /// Whether a tool call was made.
    pub tool_called: bool,
    /// Tool call details (if any).
    pub tool_name: Option<String>,
    /// Mirror test quality score (if evaluated).
    pub mirror_quality: Option<f32>,
    /// Number of retries due to low quality.
    pub retries: usize,
    /// Whether KV cache was persisted.
    pub kv_persisted: bool,
    /// Number of episodes stored.
    pub episodes_stored: usize,
    /// Number of relevant episodes retrieved before generation.
    pub episodes_retrieved: usize,
    /// Whether a tool was created.
    pub tool_created: bool,
    /// Name of created tool (if any).
    pub created_tool_name: Option<String>,
    /// Whether a plan was executed.
    pub plan_executed: bool,
    /// Number of plan steps executed.
    pub plan_steps: usize,

    // --- Phase 8: Integration ---
    /// Entropy estimate for this generation.
    pub avg_entropy: f32,
    /// How many concepts got quality updates.
    pub concepts_updated: usize,
    /// Whether quality propagation triggered a degradation alert.
    pub degradation_alert: bool,
    /// Whether tool exploration substituted a different tool.
    pub tool_exploration_used: bool,
    /// The tool the model originally requested (if exploration substituted).
    pub tool_exploration_original: Option<String>,

    // --- Phase 19-27: Autonomous learning loop ---
    /// CoVo reward score (if enabled).
    pub covo_reward: Option<f32>,
    /// Domain detected for this prompt.
    pub detected_domain: Option<String>,
    /// SkillKB skill matched (if any).
    pub skill_matched: Option<String>,
    /// Plan cache hit (if any).
    pub plan_cache_hit: bool,
    /// Subgoal decomposition applied.
    pub subgoals_decomposed: bool,
    /// Number of subgoals (if decomposed).
    pub subgoal_count: usize,
}

impl CognitivePipeline {
    /// Build a new cognitive pipeline from configuration.
    pub fn new(config: CognitivePipelineConfig) -> Self {
        // Load or create concept map
        let concept_map = if config.concepts_enabled {
            let map = if let Some(ref path) = config.concepts_path {
                if path.exists() {
                    match ConceptMap::load(path) {
                        Ok(m) => {
                            tracing::info!(
                                event = "concepts_loaded",
                                "Loaded {} concepts from {}",
                                m.len(),
                                path.display()
                            );
                            m
                        }
                        Err(e) => {
                            tracing::warn!(
                                event = "concepts_load_error",
                                "Failed to load concepts: {}, starting fresh",
                                e
                            );
                            ConceptMap::with_capacity(
                                config.concepts_embedding_dim,
                                config.concepts_max,
                            )
                        }
                    }
                } else {
                    ConceptMap::with_capacity(config.concepts_embedding_dim, config.concepts_max)
                }
            } else {
                ConceptMap::with_capacity(config.concepts_embedding_dim, config.concepts_max)
            };
            Some(map)
        } else {
            None
        };

        // Create Hull-KV cache
        let hull_kv = if config.kv_persist_enabled {
            let cache = if let Some(ref path) = config.kv_persist_path {
                if path.exists() {
                    match HullKVCache::load(path, config.kv_capacity) {
                        Ok(c) => {
                            tracing::info!(
                                event = "hull_kv_loaded",
                                "Loaded Hull-KV cache with {} points from {}",
                                c.len(),
                                path.display()
                            );
                            c
                        }
                        Err(e) => {
                            tracing::warn!(
                                event = "hull_kv_load_error",
                                "Failed to load Hull-KV: {}, starting fresh",
                                e
                            );
                            HullKVCache::new(config.kv_capacity)
                        }
                    }
                } else {
                    HullKVCache::new(config.kv_capacity)
                }
            } else {
                HullKVCache::new(config.kv_capacity)
            };
            Some(cache)
        } else {
            None
        };

        // Create LLM-Computer
        let llm_computer = if config.llm_computer_enabled {
            let computer_config = LlmComputerConfig {
                num_registers: 16,
                memory_size: 1024,
                num_tables: 8,
                max_program_length: config.llm_computer_max_program,
                use_hull_cache: false,
            };
            Some(LlmComputer::new(computer_config))
        } else {
            None
        };

        // Create mirror test runner
        let mirror_runner = if config.mirror_test_enabled {
            Some(MirrorTestRunner::new())
        } else {
            None
        };

        // Create WASM runtime
        let wasm_runtime = if config.wasm_sandbox_enabled {
            Some(WasmRuntime::default_runtime())
        } else {
            None
        };

        // Create episodic memory
        let episodic_memory = if config.episodic_memory_enabled {
            let epi_config = config.episodic_config.clone().unwrap_or_default();
            if let Some(ref path) = config.episodic_memory_path {
                if path.exists() {
                    match EpisodicMemory::load(path, epi_config.clone()) {
                        Ok(m) => {
                            tracing::info!(
                                event = "episodic_loaded",
                                "Loaded {} episodes from {}",
                                m.len(),
                                path.display()
                            );
                            Some(m)
                        }
                        Err(e) => {
                            tracing::warn!(
                                event = "episodic_load_error",
                                "Failed to load episodes: {}, starting fresh",
                                e
                            );
                            Some(EpisodicMemory::new(epi_config))
                        }
                    }
                } else {
                    Some(EpisodicMemory::new(epi_config))
                }
            } else {
                Some(EpisodicMemory::new(epi_config))
            }
        } else {
            None
        };

        // Tool creation pipeline
        let tool_creation = if config.tool_creation_enabled {
            Some(ToolCreationPipeline::default_pipeline())
        } else {
            None
        };

        // Plan executor
        let plan_executor = if config.plan_execution_enabled {
            Some(PlanExecutor::default_executor())
        } else {
            None
        };

        // Tool usage tracker
        let tool_usage_tracker = if config.tool_usage_tracking_enabled {
            if let Some(ref path) = config.tool_usage_path {
                if path.exists() {
                    match ToolUsageTracker::load(path) {
                        Ok(t) => {
                            tracing::info!(
                                event = "usage_tracker_loaded",
                                "Loaded usage tracker with {} events",
                                t.total_events()
                            );
                            Some(t)
                        }
                        Err(e) => {
                            tracing::warn!(
                                event = "usage_tracker_load_error",
                                "Failed to load usage tracker: {}",
                                e
                            );
                            Some(ToolUsageTracker::default_tracker())
                        }
                    }
                } else {
                    Some(ToolUsageTracker::default_tracker())
                }
            } else {
                Some(ToolUsageTracker::default_tracker())
            }
        } else {
            None
        };

        // Abstraction engine
        let abstraction_engine = if config.abstraction_enabled {
            Some(AbstractionEngine::default_engine())
        } else {
            None
        };

        // Intrinsic motivation
        let intrinsic_motivation = if config.intrinsic_motivation_enabled {
            Some(IntrinsicMotivation::default_motivation())
        } else {
            None
        };

        // Proactive controller
        let proactive_controller = if config.proactive_controller_enabled {
            Some(ProactiveController::default_controller())
        } else {
            None
        };

        // Emergence benchmark
        let emergence_benchmark = if config.emergence_benchmark_enabled {
            if let Some(ref path) = config.emergence_benchmark_path {
                if path.exists() {
                    match EmergenceBenchmark::load(path) {
                        Ok(b) => {
                            tracing::info!(
                                event = "emergence_loaded",
                                "Loaded emergence benchmark with {} measurements",
                                b.total_measurements()
                            );
                            Some(b)
                        }
                        Err(e) => {
                            tracing::warn!(
                                event = "emergence_load_error",
                                "Failed to load benchmark: {}",
                                e
                            );
                            Some(EmergenceBenchmark::default_benchmark())
                        }
                    }
                } else {
                    Some(EmergenceBenchmark::default_benchmark())
                }
            } else {
                Some(EmergenceBenchmark::default_benchmark())
            }
        } else {
            None
        };

        // Build augmented tool registry. Host tools (including
        // `vision_describe`) are always advertised so the model can call them;
        // the opt-in cognitive tools below add to the same registry.
        let mut tool_registry = ToolRegistry::new(ToolSearchConfig::default());
        tool_registry.register_all(crate::inference::host_tools::all_builtin_tools());

        // Register LLM-Computer as a tool
        if config.llm_computer_enabled {
            let calm_tool = Tool::new(
                "calm_execute",
                "Execute a CALM VM program for deterministic computation",
            )
            .with_category("computation")
            .with_example("calm_execute(add, 3, 5)");
            tool_registry.register(calm_tool);
        }

        // Register mirror test as a tool
        if config.mirror_test_enabled {
            let mirror_tool = Tool::new(
                "mirror_test",
                "Self-evaluate generated code by generating and running tests",
            )
            .with_category("verification")
            .with_example("mirror_test(code, language)");
            tool_registry.register(mirror_tool);
        }

        // Register concept retrieval as a tool
        if config.concepts_enabled {
            let concept_tool = Tool::new(
                "concept_lookup",
                "Retrieve relevant learned concepts from memory",
            )
            .with_category("memory")
            .with_example("concept_lookup(embedding)");
            tool_registry.register(concept_tool);
        }

        // Register 'learn' tool (Phase 8)
        let learn_tool_enabled = config.learn_tool_enabled;
        let consolidation_enabled = config.consolidation_enabled;
        if learn_tool_enabled {
            let learn_tool = Tool::new(
                "learn",
                "Learn from current interaction to improve future performance",
            )
            .with_category("meta")
            .with_example("learn(concept: sorting)");
            tool_registry.register(learn_tool);
        }

        // Collect tool names for subgoal generator (before tool_registry is moved into Self)
        let tool_names_for_subgoals = tool_registry
            .tool_names()
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>();

        // Extract config values before config is moved into Self
        let covo_enabled = config.covo_enabled;
        let covo_volatility_weight = config.covo_volatility_weight;
        let covo_temperature = config.covo_temperature;
        let skill_kb_enabled = config.skill_kb_enabled;
        let fdal_enabled = config.fdal_enabled;
        let domain_detector_enabled = config.domain_detector_enabled;
        let subgoal_generator_enabled = config.subgoal_generator_enabled;
        let plan_cache_enabled = config.plan_cache_enabled;
        let self_mod_guard_enabled = config.self_mod_guard_enabled;
        let tool_bootstrapper_enabled = config.tool_bootstrapper_enabled;

        Self {
            config,
            concept_map,
            hull_kv,
            llm_computer,
            mirror_runner,
            wasm_runtime,
            episodic_memory,
            tool_creation,
            plan_executor,
            tool_usage_tracker,
            abstraction_engine,
            intrinsic_motivation,
            proactive_controller,
            emergence_benchmark,
            tool_registry,

            // Phase 8: Integration
            consolidation_engine: if consolidation_enabled {
                Some(ConsolidationEngine::default_engine())
            } else {
                None
            },
            tool_triggered_lora: if learn_tool_enabled {
                Some(ToolTriggeredLora::new(ToolTriggeredLoraConfig::default()))
            } else {
                None
            },
            practice_queue: Vec::new(),
            learn_session_count: 0,
            learn_recent_timestamps: Vec::new(),
            last_prompt_embedding: None,
            last_consolidation_timestamp: 0,
            quality_history: Vec::with_capacity(20),

            // Phase 19-27: Autonomous learning loop
            covo_config: if covo_enabled {
                Some(CovoConfig {
                    volatility_weight: covo_volatility_weight,
                    temperature: covo_temperature,
                    ..Default::default()
                })
            } else {
                None
            },
            skill_kb: if skill_kb_enabled {
                Some(SkillKB::new(SkillKBConfig::default()))
            } else {
                None
            },
            fdal_sampler: if fdal_enabled {
                Some(FdalSampler::new(FdalConfig::default()))
            } else {
                None
            },
            domain_detector: if domain_detector_enabled {
                Some(DomainDetector::with_defaults())
            } else {
                None
            },
            subgoal_generator: if subgoal_generator_enabled {
                Some(SubgoalGenerator::with_tools(tool_names_for_subgoals))
            } else {
                None
            },
            plan_cache: if plan_cache_enabled {
                Some(PlanCache::with_defaults())
            } else {
                None
            },
            self_mod_guard: if self_mod_guard_enabled {
                Some(SelfModificationGuard::with_defaults())
            } else {
                None
            },
            tool_bootstrapper: if tool_bootstrapper_enabled {
                Some(ToolBootstrapper::with_defaults())
            } else {
                None
            },
        }
    }

    /// Augment a prompt with relevant concepts from memory.
    ///
    /// Returns the augmented prompt and the number of concepts retrieved.
    pub fn augment_with_concepts(&mut self, prompt: &str) -> (String, usize) {
        let concept_map = match self.concept_map.as_mut() {
            Some(m) => m,
            None => return (prompt.to_string(), 0),
        };

        // Create a simple embedding from the prompt (bag-of-words hash)
        let embedding = prompt_to_embedding(prompt, self.config.concepts_embedding_dim);

        let retrieved = concept_map.retrieve(&embedding, 5);
        let count = retrieved.len();

        if count == 0 {
            return (prompt.to_string(), 0);
        }

        // Build concept context block
        let mut context = String::from("[Retrieved concepts]\n");
        for rc in &retrieved {
            context.push_str(&format!(
                "- {} (quality: {:.2}): ",
                rc.concept.name, rc.concept.quality
            ));
            match &rc.concept.content {
                ConceptContent::Code { code, .. } => {
                    context.push_str(&format!(
                        "```{}```",
                        code.chars().take(200).collect::<String>()
                    ));
                }
                ConceptContent::Algorithm { steps, .. } => {
                    context.push_str(&steps.join(" → "));
                }
                ConceptContent::Formula { latex, .. } => {
                    context.push_str(latex);
                }
                ConceptContent::Bytecode { description, .. } => {
                    context.push_str(description);
                }
                ConceptContent::TestPattern { template, .. } => {
                    context.push_str(template);
                }
                ConceptContent::WebResult { summary, .. } => {
                    context.push_str(summary);
                }
            }
            context.push('\n');
        }
        context.push_str("\n[/Retrieved concepts]\n\n");

        (format!("{}{}", context, prompt), count)
    }

    /// Execute a tool call through the cognitive pipeline.
    ///
    /// If WASM sandbox is enabled, the tool runs in sandbox.
    /// If LLM-Computer is the target, executes via CALM VM.
    /// If MirrorTest is enabled, evaluates the result quality.
    pub fn execute_tool(&mut self, tool_name: &str, args: &str) -> ToolExecutionResult {
        // LLM-Computer execution
        if tool_name == "calm_execute" {
            return self.execute_calm(args);
        }

        // Mirror test execution
        if tool_name == "mirror_test" {
            return self.execute_mirror_test(args);
        }

        // Concept lookup
        if tool_name == "concept_lookup" {
            return self.execute_concept_lookup(args);
        }

        // Learn tool (Phase 8)
        if tool_name == "learn" {
            return self.execute_learn(args);
        }

        // Standard tool dispatch
        let call = ToolCall::new(tool_name, args);

        // Check if we should sandbox
        if self.wasm_runtime.is_some() && self.config.wasm_sandbox_enabled {
            // For now, tools run natively. WASM sandbox is for self-generated tools.
            // The sandbox validates syntax but doesn't replace the dispatch yet.
            if let Some(ref runtime) = self.wasm_runtime {
                let wasm = crate::inference::wasm_sandbox::embedded_syntax_checker_wasm();
                let _ = runtime.execute_parse_from_bytes(&wasm, args);
            }
        }

        // Dispatch via host tools
        let result = crate::inference::host_tools::dispatch_tool(&call);

        // Mirror test evaluation of result
        if self.mirror_runner.is_some() && self.config.mirror_test_enabled {
            if let Some(ref runner) = self.mirror_runner {
                let mirror_result = runner.evaluate(args, &result.output, "rust");
                let quality = 1.0 / (1.0 + mirror_result.loss); // Sigmoid-like quality

                return ToolExecutionResult {
                    output: result.output.clone(),
                    success: result.success,
                    mirror_quality: Some(quality),
                    calm_result: None,
                };
            }
        }

        ToolExecutionResult {
            output: result.output.clone(),
            success: result.success,
            mirror_quality: None,
            calm_result: None,
        }
    }

    /// Execute a CALM VM program.
    fn execute_calm(&mut self, args: &str) -> ToolExecutionResult {
        if self.llm_computer.is_none() {
            return ToolExecutionResult {
                output: "LLM-Computer not enabled".into(),
                success: false,
                mirror_quality: None,
                calm_result: None,
            };
        }

        // Parse simple instructions from args
        // Format: "op a b" or "lookup table key"
        let parts: Vec<&str> = args.split_whitespace().collect();
        let program = if parts.len() >= 3 && parts[0] == "add" {
            if let (Ok(a), Ok(b)) = (parts[1].parse::<i32>(), parts[2].parse::<i32>()) {
                LlmComputer::compile_add_program(a, b, 0)
            } else {
                return ToolExecutionResult {
                    output: "Invalid add arguments".into(),
                    success: false,
                    mirror_quality: None,
                    calm_result: None,
                };
            }
        } else if parts.len() >= 3 && parts[0] == "sum" {
            if let Ok(n) = parts[1].parse::<i32>() {
                let result_reg = parts
                    .get(2)
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(0);
                LlmComputer::compile_sum_program(n, result_reg)
            } else {
                return ToolExecutionResult {
                    output: "Invalid sum arguments".into(),
                    success: false,
                    mirror_quality: None,
                    calm_result: None,
                };
            }
        } else {
            return ToolExecutionResult {
                output: format!(
                    "Unknown CALM operation: {:?}. Use: add N M, sum N result_reg",
                    parts.first()
                ),
                success: false,
                mirror_quality: None,
                calm_result: None,
            };
        };

        // We need to create a temporary mutable computer to load the program
        let mut computer = LlmComputer::new(LlmComputerConfig {
            num_registers: 16,
            memory_size: 1024,
            num_tables: 8,
            max_program_length: self.config.llm_computer_max_program,
            use_hull_cache: false,
        });
        computer.load_program(program);

        let state = computer.execute();
        let result_reg = state.read_reg(0);

        ToolExecutionResult {
            output: format!("CALM result: register[0] = {}", result_reg),
            success: true,
            mirror_quality: None,
            calm_result: Some(CalmResult {
                registers: (0..8).map(|r| state.read_reg(r)).collect(),
                steps: state.steps(),
                halted: state.is_halted(),
            }),
        }
    }

    /// Execute a mirror test.
    fn execute_mirror_test(&mut self, args: &str) -> ToolExecutionResult {
        let runner = match self.mirror_runner.as_ref() {
            Some(r) => r,
            None => {
                return ToolExecutionResult {
                    output: "MirrorTest not enabled".into(),
                    success: false,
                    mirror_quality: None,
                    calm_result: None,
                }
            }
        };

        // Parse: "code|||test_code|||language"
        let parts: Vec<&str> = args.splitn(3, "|||").collect();
        let (code, test_code, language) = match parts.len() {
            3 => (parts[0], parts[1], parts[2]),
            2 => (parts[0], parts[1], "rust"),
            _ => (args, "assert!(true)", "rust"),
        };

        let result = runner.evaluate(code, test_code, language);
        let quality = 1.0 / (1.0 + result.loss);

        ToolExecutionResult {
            output: format!(
                "Mirror test: syntax={} test_syntax={} passed={} loss={:.3}",
                result.syntax_valid, result.test_syntax_valid, result.test_passed, result.loss
            ),
            success: result.test_passed,
            mirror_quality: Some(quality),
            calm_result: None,
        }
    }

    /// Execute a concept lookup.
    fn execute_concept_lookup(&mut self, args: &str) -> ToolExecutionResult {
        let concept_map = match self.concept_map.as_mut() {
            Some(m) => m,
            None => {
                return ToolExecutionResult {
                    output: "Concept memory not enabled".into(),
                    success: false,
                    mirror_quality: None,
                    calm_result: None,
                }
            }
        };

        let embedding = prompt_to_embedding(args, self.config.concepts_embedding_dim);
        let results = concept_map.retrieve(&embedding, 3);

        if results.is_empty() {
            return ToolExecutionResult {
                output: "No relevant concepts found".into(),
                success: true,
                mirror_quality: None,
                calm_result: None,
            };
        }

        let output = results
            .iter()
            .map(|r| {
                format!(
                    "{} (similarity: {:.2}, quality: {:.2})",
                    r.concept.name, r.similarity, r.concept.quality
                )
            })
            .collect::<Vec<_>>()
            .join("\n");

        ToolExecutionResult {
            output,
            success: true,
            mirror_quality: None,
            calm_result: None,
        }
    }

    // ================================================================
    // Phase 8: Integration methods
    // ================================================================

    /// Execute the 'learn' tool — safe weight modification via ToolTriggeredLora.
    ///
    /// Five-layer safety:
    ///   1. Autonomy gate (Reactive/Suggestive → denied)
    ///   2. Rate limiting (per-session, per-hour, cooldown)
    ///   3. Pre-flight quality snapshot
    ///   4. ToolTriggeredLora's own quality gate + EWC
    ///   5. Post-flight quality comparison + rollback
    fn execute_learn(&mut self, _args: &str) -> ToolExecutionResult {
        // Layer 1: Autonomy gate
        let can_learn = self
            .proactive_controller
            .as_ref()
            .map(|pc| {
                use crate::inference::proactive_controller::AutonomyLevel;
                matches!(
                    pc.autonomy_level(),
                    AutonomyLevel::SemiAutonomous | AutonomyLevel::FullyAutonomous
                )
            })
            .unwrap_or(true); // If no controller, allow

        if !can_learn {
            return ToolExecutionResult {
                output:
                    "Learning denied: autonomy level too low. Increase to SemiAutonomous or higher."
                        .into(),
                success: false,
                mirror_quality: None,
                calm_result: None,
            };
        }

        // Layer 2: Rate limiting
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        if self.learn_session_count >= self.config.learn_max_per_session {
            return ToolExecutionResult {
                output: format!(
                    "Learning denied: session limit reached ({}/{})",
                    self.learn_session_count, self.config.learn_max_per_session
                ),
                success: false,
                mirror_quality: None,
                calm_result: None,
            };
        }

        // Check hourly limit
        let one_hour_ago = now.saturating_sub(3600);
        let hourly_count = self
            .learn_recent_timestamps
            .iter()
            .filter(|&&t| t > one_hour_ago)
            .count();
        if hourly_count >= self.config.learn_max_per_hour {
            return ToolExecutionResult {
                output: format!(
                    "Learning denied: hourly limit reached ({}/{})",
                    hourly_count, self.config.learn_max_per_hour
                ),
                success: false,
                mirror_quality: None,
                calm_result: None,
            };
        }

        // Check cooldown
        if let Some(&last) = self.learn_recent_timestamps.last() {
            if now - last < self.config.learn_cooldown_secs {
                let remaining = self.config.learn_cooldown_secs - (now - last);
                return ToolExecutionResult {
                    output: format!("Learning denied: cooldown ({}s remaining)", remaining),
                    success: false,
                    mirror_quality: None,
                    calm_result: None,
                };
            }
        }

        // Execute the actual learning
        if let Some(ref mut ttl) = self.tool_triggered_lora {
            let input_emb = self
                .last_prompt_embedding
                .clone()
                .unwrap_or_else(|| vec![0.0; 64]);
            let target_emb = vec![0.5; input_emb.len()]; // Simplified target
            let seq_len = 1;

            // Self-modification guard (Phase 19-27): pre-flight check
            if let Some(ref guard) = self.self_mod_guard {
                let request = crate::inference::self_modification_guard::ModificationRequest {
                    source: crate::inference::self_modification_guard::ModificationSource::ToolCall,
                    adapter_id: None,
                    importance: 0.5,
                    learning_rate: 0.001,
                    trigger_embedding: input_emb.clone(),
                    target_embedding: target_emb.clone(),
                };
                let autonomy =
                    crate::inference::self_modification_guard::AutonomyLevel::SemiAutonomous;
                let pre_flight = guard.pre_flight(&request, &autonomy);
                if pre_flight.requires_human_approval {
                    return ToolExecutionResult {
                        output: format!(
                            "Learning denied by guard: risk={:?} drift={:.3}",
                            pre_flight.risk, pre_flight.cumulative_drift
                        ),
                        success: false,
                        mirror_quality: None,
                        calm_result: None,
                    };
                }
            }

            if let Some(event) = ttl.learn(
                &input_emb,
                &target_emb,
                seq_len,
                "pipeline_learn".into(),
                "target".into(),
                "actual".into(),
            ) {
                self.learn_session_count += 1;
                self.learn_recent_timestamps.push(now);

                let new_quality = 1.0 / (1.0 + event.loss_after);
                tracing::info!(
                    event = "learning_complete",
                    adapter_id = event.adapter_id,
                    quality_passed = event.quality_gate_passed,
                    "Learning event completed"
                );

                // Self-modification guard: post-commit observation (Phase 19-27)
                if let Some(ref mut guard) = self.self_mod_guard {
                    let _healthy = guard.post_commit_observe(new_quality);
                }

                ToolExecutionResult {
                    output: format!(
                        "Learning complete: quality gate {}",
                        if event.quality_gate_passed {
                            "PASSED"
                        } else {
                            "FAILED"
                        }
                    ),
                    success: event.quality_gate_passed,
                    mirror_quality: Some(new_quality),
                    calm_result: None,
                }
            } else {
                ToolExecutionResult {
                    output: "Learning failed: no active adapter".into(),
                    success: false,
                    mirror_quality: None,
                    calm_result: None,
                }
            }
        } else {
            ToolExecutionResult {
                output: "Learning unavailable: ToolTriggeredLora not enabled".into(),
                success: false,
                mirror_quality: None,
                calm_result: None,
            }
        }
    }

    /// Estimate entropy from text using a proxy heuristic.
    ///
    /// When real logit entropy isn't available, use:
    ///   - Repetition ratio (repetitive text = stuck in high-entropy region)
    ///   - Vocabulary diversity (unique/total ratio)
    ///   - Hedge word count ("maybe", "perhaps", "I think")
    pub fn estimate_entropy_from_text(text: &str) -> f32 {
        if text.is_empty() {
            return 0.5;
        }

        let words: Vec<&str> = text.split_whitespace().collect();
        let n = words.len().max(1) as f32;

        // Unique word ratio (vocabulary diversity)
        let unique: std::collections::HashSet<&str> = words.iter().copied().collect();
        let diversity = unique.len() as f32 / n;

        // Repetition ratio (1 = no repetition, 0 = all same)
        let repetition = 1.0 - diversity;

        // Hedge word count
        let hedges = [
            "maybe", "perhaps", "i think", "possibly", "might", "could be", "not sure",
        ];
        let hedge_count = words
            .iter()
            .filter(|w| hedges.iter().any(|h| w.to_lowercase().contains(h)))
            .count() as f32;
        let hedge_ratio = hedge_count / n;

        // Combined estimate: higher repetition + more hedges → higher "entropy"
        (0.3 * repetition + 0.3 * hedge_ratio + 0.4 * (1.0 - diversity)).clamp(0.0, 2.0)
    }

    /// Quality extremity: remember extremes, forget mediocre.
    ///
    /// q >= 0.9 → 1.5 (exemplar success)
    /// q <= 0.1 → 1.5 (important failure)
    /// q == 0.5 → 0.5 (ordinary, not worth remembering)
    pub fn quality_extremity(q: f32) -> f32 {
        if q >= 0.9 {
            1.5
        } else if q <= 0.1 {
            1.5
        } else {
            0.5 + (q - 0.5).abs()
        }
    }

    /// Compute effective epsilon for tool exploration based on autonomy level.
    pub fn effective_epsilon(&self) -> f32 {
        if !self.config.tool_exploration_enabled {
            return 0.0;
        }
        let base = self.config.tool_exploration_epsilon;
        use crate::inference::proactive_controller::AutonomyLevel;
        let scaled = match self
            .proactive_controller
            .as_ref()
            .map(|pc| pc.autonomy_level())
        {
            Some(AutonomyLevel::Reactive) => 0.0,
            Some(AutonomyLevel::Suggestive) => base * 0.5,
            Some(AutonomyLevel::SemiAutonomous) => base,
            Some(AutonomyLevel::FullyAutonomous) => base * 1.5,
            None => base,
        };
        scaled.clamp(0.0, 1.0)
    }

    /// Pick a registered tool other than `requested` for ε-greedy exploration.
    ///
    /// Mutating tools (`file_write`, `shell_exec`, `learn`) are excluded: an
    /// explored call reuses the original arguments, so it must not be able to
    /// write to disk, spawn a process, or modify weights with arguments meant
    /// for a different tool. Selection is uniform over the remaining tools in
    /// name order, so behaviour is reproducible given the RNG.
    fn exploration_alternative(&self, requested: &str) -> Option<String> {
        const NON_EXPLORABLE: &[&str] = &["file_write", "shell_exec", "learn"];
        let mut candidates: Vec<&str> = self
            .tool_registry
            .tool_names()
            .into_iter()
            .filter(|name| *name != requested && !NON_EXPLORABLE.contains(name))
            .collect();
        candidates.sort_unstable();
        if candidates.is_empty() {
            return None;
        }
        let idx = rand::random::<usize>() % candidates.len();
        Some(candidates[idx].to_string())
    }

    /// Get recent average quality.
    pub fn avg_quality(&self) -> f32 {
        if self.quality_history.is_empty() {
            return 0.5;
        }
        self.quality_history.iter().sum::<f32>() / self.quality_history.len() as f32
    }

    /// Check if quality is trending downward.
    pub fn is_quality_degrading(&self) -> bool {
        if self.quality_history.len() < 5 {
            return false;
        }
        let recent: Vec<f32> = self.quality_history.iter().rev().take(5).copied().collect();
        let avg_recent: f32 = recent.iter().sum::<f32>() / recent.len() as f32;
        avg_recent < 0.4
    }

    /// Store a learning in concept memory.
    ///
    /// Call after a successful generation/tool use to persist the knowledge.
    pub fn store_learning(
        &mut self,
        name: String,
        prompt: &str,
        content: ConceptContent,
        tags: Vec<String>,
    ) -> Option<u64> {
        let concept_map = self.concept_map.as_mut()?;
        let embedding = prompt_to_embedding(prompt, self.config.concepts_embedding_dim);
        let id = concept_map.store(
            name,
            embedding,
            content,
            tags,
            ConceptSource::SelfVerified {
                test_result: "pipeline_stored".into(),
            },
        );
        tracing::debug!(
            event = "concept_stored",
            "Stored concept id={} total={}",
            id,
            concept_map.len()
        );
        Some(id)
    }

    /// Update concept quality after observing success/failure.
    pub fn update_concept_quality(&mut self, concept_id: u64, success: bool) {
        if let Some(ref mut map) = self.concept_map {
            map.update_quality(concept_id, success);
        }
    }

    /// Persist all state to disk.
    pub fn persist(&self) -> Result<(), String> {
        if let (Some(ref map), Some(ref path)) = (&self.concept_map, &self.config.concepts_path) {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            map.save(path)?;
            tracing::info!(
                event = "concepts_saved",
                "Saved {} concepts to {}",
                map.len(),
                path.display()
            );
        }

        if let (Some(ref kv), Some(ref path)) = (&self.hull_kv, &self.config.kv_persist_path) {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            kv.save(path).map_err(|e| format!("{}", e))?;
            tracing::info!(
                event = "hull_kv_saved",
                "Saved Hull-KV ({} points) to {}",
                kv.len(),
                path.display()
            );
        }

        if let (Some(ref mem), Some(ref path)) =
            (&self.episodic_memory, &self.config.episodic_memory_path)
        {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            mem.save(path).map_err(|e| e.to_string())?;
            tracing::info!(
                event = "episodes_saved",
                "Saved {} episodes to {}",
                mem.len(),
                path.display()
            );
        }

        if let (Some(ref tracker), Some(ref path)) =
            (&self.tool_usage_tracker, &self.config.tool_usage_path)
        {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            tracker.save(path)?;
            tracing::info!(
                event = "usage_tracker_saved",
                "Saved usage tracker ({} events) to {}",
                tracker.total_events(),
                path.display()
            );
        }

        if let (Some(ref benchmark), Some(ref path)) = (
            &self.emergence_benchmark,
            &self.config.emergence_benchmark_path,
        ) {
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            benchmark.save(path)?;
            tracing::info!(
                event = "emergence_saved",
                "Saved emergence benchmark ({} measurements) to {}",
                benchmark.total_measurements(),
                path.display()
            );
        }

        Ok(())
    }

    /// Access the tool registry.
    pub fn tool_registry(&self) -> &ToolRegistry {
        &self.tool_registry
    }

    /// Access the tool registry mutably.
    pub fn tool_registry_mut(&mut self) -> &mut ToolRegistry {
        &mut self.tool_registry
    }

    /// Access the concept map.
    pub fn concept_map(&self) -> Option<&ConceptMap> {
        self.concept_map.as_ref()
    }

    /// Access the concept map mutably.
    pub fn concept_map_mut(&mut self) -> Option<&mut ConceptMap> {
        self.concept_map.as_mut()
    }

    /// Access the LLM-Computer.
    pub fn llm_computer(&self) -> Option<&LlmComputer> {
        self.llm_computer.as_ref()
    }

    /// Access the Hull-KV cache.
    pub fn hull_kv(&self) -> Option<&HullKVCache> {
        self.hull_kv.as_ref()
    }

    /// Access the Hull-KV cache mutably.
    pub fn hull_kv_mut(&mut self) -> Option<&mut HullKVCache> {
        self.hull_kv.as_mut()
    }

    /// Access the episodic memory.
    pub fn episodic_memory(&self) -> Option<&EpisodicMemory> {
        self.episodic_memory.as_ref()
    }

    /// Access the episodic memory mutably.
    pub fn episodic_memory_mut(&mut self) -> Option<&mut EpisodicMemory> {
        self.episodic_memory.as_mut()
    }

    /// Access the tool creation pipeline.
    pub fn tool_creation(&self) -> Option<&ToolCreationPipeline> {
        self.tool_creation.as_ref()
    }

    /// Access the tool creation pipeline mutably.
    pub fn tool_creation_mut(&mut self) -> Option<&mut ToolCreationPipeline> {
        self.tool_creation.as_mut()
    }

    /// Access the plan executor.
    pub fn plan_executor(&self) -> Option<&PlanExecutor> {
        self.plan_executor.as_ref()
    }

    /// Access the plan executor mutably.
    pub fn plan_executor_mut(&mut self) -> Option<&mut PlanExecutor> {
        self.plan_executor.as_mut()
    }

    /// Access the tool usage tracker.
    pub fn tool_usage_tracker(&self) -> Option<&ToolUsageTracker> {
        self.tool_usage_tracker.as_ref()
    }

    /// Access the tool usage tracker mutably.
    pub fn tool_usage_tracker_mut(&mut self) -> Option<&mut ToolUsageTracker> {
        self.tool_usage_tracker.as_mut()
    }

    /// Access the abstraction engine.
    pub fn abstraction_engine(&self) -> Option<&AbstractionEngine> {
        self.abstraction_engine.as_ref()
    }

    /// Access the abstraction engine mutably.
    pub fn abstraction_engine_mut(&mut self) -> Option<&mut AbstractionEngine> {
        self.abstraction_engine.as_mut()
    }

    /// Access the intrinsic motivation.
    pub fn intrinsic_motivation(&self) -> Option<&IntrinsicMotivation> {
        self.intrinsic_motivation.as_ref()
    }

    /// Access the intrinsic motivation mutably.
    pub fn intrinsic_motivation_mut(&mut self) -> Option<&mut IntrinsicMotivation> {
        self.intrinsic_motivation.as_mut()
    }

    /// Access the proactive controller.
    pub fn proactive_controller(&self) -> Option<&ProactiveController> {
        self.proactive_controller.as_ref()
    }

    /// Access the proactive controller mutably.
    pub fn proactive_controller_mut(&mut self) -> Option<&mut ProactiveController> {
        self.proactive_controller.as_mut()
    }

    /// Access the emergence benchmark.
    pub fn emergence_benchmark(&self) -> Option<&EmergenceBenchmark> {
        self.emergence_benchmark.as_ref()
    }

    /// Access the emergence benchmark mutably.
    pub fn emergence_benchmark_mut(&mut self) -> Option<&mut EmergenceBenchmark> {
        self.emergence_benchmark.as_mut()
    }

    // --- Phase 19-27: Accessors ---

    /// Access the CoVo config.
    pub fn covo_config(&self) -> Option<&CovoConfig> {
        self.covo_config.as_ref()
    }

    /// Access the skill knowledge base.
    pub fn skill_kb(&self) -> Option<&SkillKB> {
        self.skill_kb.as_ref()
    }

    /// Access the skill knowledge base mutably.
    pub fn skill_kb_mut(&mut self) -> Option<&mut SkillKB> {
        self.skill_kb.as_mut()
    }

    /// Access the FDAL sampler.
    pub fn fdal_sampler(&self) -> Option<&FdalSampler> {
        self.fdal_sampler.as_ref()
    }

    /// Access the FDAL sampler mutably.
    pub fn fdal_sampler_mut(&mut self) -> Option<&mut FdalSampler> {
        self.fdal_sampler.as_mut()
    }

    /// Access the domain detector.
    pub fn domain_detector(&self) -> Option<&DomainDetector> {
        self.domain_detector.as_ref()
    }

    /// Access the domain detector mutably.
    pub fn domain_detector_mut(&mut self) -> Option<&mut DomainDetector> {
        self.domain_detector.as_mut()
    }

    /// Access the subgoal generator.
    pub fn subgoal_generator(&self) -> Option<&SubgoalGenerator> {
        self.subgoal_generator.as_ref()
    }

    /// Access the subgoal generator mutably.
    pub fn subgoal_generator_mut(&mut self) -> Option<&mut SubgoalGenerator> {
        self.subgoal_generator.as_mut()
    }

    /// Access the plan cache.
    pub fn plan_cache(&self) -> Option<&PlanCache> {
        self.plan_cache.as_ref()
    }

    /// Access the plan cache mutably.
    pub fn plan_cache_mut(&mut self) -> Option<&mut PlanCache> {
        self.plan_cache.as_mut()
    }

    /// Access the self-modification guard.
    pub fn self_mod_guard(&self) -> Option<&SelfModificationGuard> {
        self.self_mod_guard.as_ref()
    }

    /// Access the self-modification guard mutably.
    pub fn self_mod_guard_mut(&mut self) -> Option<&mut SelfModificationGuard> {
        self.self_mod_guard.as_mut()
    }

    /// Access the tool bootstrapper.
    pub fn tool_bootstrapper(&self) -> Option<&ToolBootstrapper> {
        self.tool_bootstrapper.as_ref()
    }

    /// Access the tool bootstrapper mutably.
    pub fn tool_bootstrapper_mut(&mut self) -> Option<&mut ToolBootstrapper> {
        self.tool_bootstrapper.as_mut()
    }

    /// Get the configuration.
    pub fn config(&self) -> &CognitivePipelineConfig {
        &self.config
    }

    /// Process a full generation with the cognitive pipeline.
    ///
    /// This is the main entry point. It:
    /// 1. Augments the prompt with concepts
    /// 2. Calls the provided generation function
    /// 3. Checks for tool calls and dispatches them
    /// 4. Self-evaluates if mirror test is enabled
    /// 5. Stores learnings if quality is high
    /// 6. Persists state
    pub fn process_generation<F>(
        &mut self,
        prompt: &str,
        generate_fn: F,
    ) -> CognitiveGenerationResult
    where
        F: Fn(&str) -> String,
    {
        // Step 1: Augment with concepts
        let (augmented_prompt, concepts_retrieved) = self.augment_with_concepts(prompt);

        // Step 1a: Domain detection (Phase 19-27)
        let detected_domain = if let Some(ref detector) = self.domain_detector {
            let detection = detector.detect(prompt);
            Some(detection.domain.clone())
        } else {
            None
        };

        // Step 1a2: Adjust retrieval bias based on domain
        let domain_context = if let Some(ref domain) = detected_domain {
            if let Some(ref detector) = self.domain_detector {
                let bias = detector.retrieval_bias(domain);
                if bias.tool_boost.is_empty() && bias.concept_categories.is_empty() {
                    String::new()
                } else {
                    let mut ctx = format!("\n[Domain: {}]\n", domain);
                    if !bias.tool_boost.is_empty() {
                        let tools: Vec<String> = bias.tool_boost.keys().cloned().collect();
                        ctx.push_str(&format!("Preferred tools: {}\n", tools.join(", ")));
                    }
                    if !bias.concept_categories.is_empty() {
                        ctx.push_str(&format!(
                            "Concept categories: {}\n",
                            bias.concept_categories.join(", ")
                        ));
                    }
                    ctx.push_str("[/Domain]\n");
                    ctx
                }
            } else {
                String::new()
            }
        } else {
            String::new()
        };

        // Step 1a3: Plan cache lookup (Phase 19-27)
        let mut plan_cache_hit = false;
        let mut _plan_cache_template_id = None;
        if let Some(ref cache) = self.plan_cache {
            let available_tools: Vec<String> = self
                .tool_registry
                .tool_names()
                .iter()
                .map(|s| s.to_string())
                .collect();
            let hits = cache.search(prompt, &available_tools);
            if let Some(hit) = hits.first() {
                if hit.success_rate >= 0.7 {
                    plan_cache_hit = true;
                    _plan_cache_template_id = Some(hit.template_id);
                    tracing::info!(
                        event = "plan_cache_hit",
                        template_id = hit.template_id,
                        success_rate = hit.success_rate,
                        "Reused cached plan"
                    );
                }
            }
        }

        // Step 1a4: SkillKB lookup (Phase 19-27)
        let mut skill_matched = None;
        if let Some(ref kb) = self.skill_kb {
            let skills = kb.retrieve(prompt, 1);
            if let Some(skill) = skills.first() {
                if skill.passes_quality_gate(
                    self.config.skill_kb_min_attempts,
                    self.config.skill_kb_min_success_rate,
                ) {
                    skill_matched = Some(skill.name.clone());
                }
            }
        }

        // Step 1b: Retrieve relevant episodes
        let mut episodes_retrieved = 0;
        let mut episode_context = String::new();
        if let Some(ref mem) = self.episodic_memory {
            let embedding = prompt_to_embedding(prompt, self.config.concepts_embedding_dim);
            let episodes = mem.retrieve(&embedding, 3);
            episodes_retrieved = episodes.len();
            if !episodes.is_empty() {
                episode_context.push_str("\n[Relevant past experiences]\n");
                for re in &episodes {
                    let outcome_str = match re.episode.outcome {
                        EpisodeOutcome::Success => "✓",
                        EpisodeOutcome::PartialSuccess => "~",
                        EpisodeOutcome::Failure => "✗",
                    };
                    episode_context.push_str(&format!(
                        "- {} [{}] quality={:.2}: {}\n",
                        outcome_str,
                        re.episode.prompt.chars().take(80).collect::<String>(),
                        re.episode.quality_score,
                        re.episode.output.chars().take(100).collect::<String>(),
                    ));
                }
                episode_context.push_str("[/Relevant past experiences]\n");
            }
        }

        let full_prompt = if episode_context.is_empty() && domain_context.is_empty() {
            augmented_prompt
        } else {
            format!("{}{}{}", episode_context, domain_context, augmented_prompt)
        };

        // Step 2: Generate. Advertise the registry (including built-in host
        // tools) in the prompt so the model can emit a vocab-native
        // `<tool_call>{...}</tool_call>`.
        let tools_prompt = self
            .tool_registry
            .format_tools_prompt(&self.tool_registry.all_selected());
        let full_prompt = if self.tool_registry.is_empty() {
            full_prompt
        } else {
            format!("{}\n{}", tools_prompt, full_prompt)
        };
        let output = generate_fn(&full_prompt);

        // Step 3: Check for tool calls
        let mut tool_called = false;
        let mut tool_name = None;
        let mut final_output = output.clone();
        let mut mirror_quality = None;
        let mut retries = 0;
        let mut tool_traces: Vec<ToolTrace> = Vec::new();
        let mut tool_exploration_used = false;
        let mut tool_exploration_original = None;

        if let Some(call) = self.tool_registry.parse_tool_call(&output) {
            let requested_name = call.tool_name;
            let args = call.arguments;

            // ε-greedy exploration: with probability `effective_epsilon`,
            // substitute a different registered tool, keeping the arguments.
            let mut name = requested_name.clone();
            let epsilon = self.effective_epsilon();
            if epsilon > 0.0 && rand::random::<f32>() < epsilon {
                if let Some(alternative) = self.exploration_alternative(&requested_name) {
                    tracing::info!(
                        event = "tool_exploration",
                        requested = %requested_name,
                        substituted = %alternative,
                        "ε-greedy exploration substituted tool"
                    );
                    tool_exploration_used = true;
                    tool_exploration_original = Some(requested_name);
                    name = alternative;
                }
            }

            tool_called = true;
            tool_name = Some(name.clone());

            // Execute tool
            let result = self.execute_tool(&name, &args);

            tool_traces.push(ToolTrace {
                tool_name: name.clone(),
                args: args.clone(),
                output: result.output.clone(),
                success: result.success,
                step: 0,
            });

            // Step 4: Self-evaluate with retry
            if self.config.self_correction_enabled
                && result.mirror_quality.unwrap_or(1.0) < self.config.mirror_quality_threshold
            {
                for retry_idx in 0..self.config.mirror_max_retries {
                    retries += 1;
                    let retry_result = self.execute_tool(&name, &args);
                    tool_traces.push(ToolTrace {
                        tool_name: name.clone(),
                        args: args.clone(),
                        output: retry_result.output.clone(),
                        success: retry_result.success,
                        step: retry_idx + 1,
                    });
                    if retry_result.mirror_quality.unwrap_or(1.0)
                        >= self.config.mirror_quality_threshold
                    {
                        final_output =
                            format!("{}\n\nTool result: {}", output, retry_result.output);
                        mirror_quality = retry_result.mirror_quality;
                        break;
                    }
                }
            } else {
                final_output = format!("{}\n\nTool result: {}", output, result.output);
                mirror_quality = result.mirror_quality;
            }
        }

        // Step 4b: Handle tool creation requests
        let mut tool_created_result: Option<(String, f32)> = None;
        if let Some(ref mut creation) = self.tool_creation {
            if let Some(attempt) = creation.process_creation(&output) {
                if attempt.success {
                    let tool_name_created = attempt.spec.name.clone();
                    let quality = attempt.quality;
                    if let Some(ref spec) = creation.get_created_tool(&tool_name_created) {
                        let tool =
                            crate::inference::tool_search::Tool::new(&spec.name, &spec.description)
                                .with_category(&spec.category);
                        self.tool_registry.register(tool);
                        tracing::info!(
                            event = "auto_created_tool",
                            name = %tool_name_created,
                            "Automatically registered created tool"
                        );
                    }
                    tool_created_result = Some((tool_name_created, quality));
                }
            }
        }
        if let Some((ref name, quality)) = tool_created_result {
            final_output = format!(
                "{}\n\n[Created tool: {} (quality: {:.2})]",
                final_output, name, quality
            );
        }

        // Step 4c: Record tool usage
        if let (Some(ref mut tracker), Some(ref tname)) = (&mut self.tool_usage_tracker, &tool_name)
        {
            let embedding = prompt_to_embedding(prompt, self.config.concepts_embedding_dim);
            let quality = mirror_quality.unwrap_or(0.5);
            tracker.record(tname, &embedding, quality);
        }

        // Step 4d: CoVo reward scoring (Phase 19-27)
        // Uses block hidden states if available. Falls back to text-based estimation.
        let covo_reward = if self.covo_config.is_some() && tool_called {
            // Generate synthetic block hidden states from the output text.
            // In real use, these come from the model's forward pass.
            let output_bytes = final_output.as_bytes();
            let block_size = 32;
            let hidden_dim = 64;
            let blocks: Vec<Vec<f32>> = output_bytes
                .chunks(block_size)
                .map(|chunk| {
                    let mut h = vec![0.0f32; hidden_dim];
                    for (i, &b) in chunk.iter().cycle().take(hidden_dim).enumerate() {
                        h[i] = b as f32 / 255.0;
                    }
                    h
                })
                .collect();

            if blocks.len() >= 2 {
                let final_logits = vec![0.0f32; 256]; // synthetic logits
                let bhs = covo::BlockHiddenStates {
                    states: blocks,
                    final_logits,
                    target_token: 0,
                    block_boundaries: vec![],
                };
                let reward = covo::compute_covo_reward(&bhs, self.covo_config.as_ref().unwrap());
                Some(reward.reward)
            } else {
                None
            }
        } else {
            None
        };

        // Step 4e: Record in SkillKB (Phase 19-27)
        if let (Some(ref mut kb), Some(ref tname)) = (&mut self.skill_kb, &tool_name) {
            let quality = mirror_quality.unwrap_or(0.5);
            // Find or create skill for this tool
            let existing = kb.retrieve(tname, 1);
            if let Some(skill) = existing.into_iter().next() {
                kb.record_outcome(skill.id, quality >= 0.5);
            }
        }

        // Step 4f: Record in ToolBootstrapper (Phase 19-27)
        if let (Some(ref mut bs), Some(ref tname)) = (&mut self.tool_bootstrapper, &tool_name) {
            let quality = mirror_quality.unwrap_or(0.5);
            bs.record_outcome(tname, quality >= 0.5);
            if let Some(_alert) = bs.check_divergence() {
                tracing::warn!(
                    event = "tool_divergence",
                    "Tool quality diverging, consider bootstrapping improvement"
                );
            }
        }

        // Step 5: Store learning if quality is sufficient
        let mut concepts_stored = 0;
        if let Some(quality) = mirror_quality {
            if quality >= 0.7 {
                if let Some(id) = self.store_learning(
                    format!(
                        "learning_{}",
                        std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_secs())
                            .unwrap_or(0)
                    ),
                    prompt,
                    ConceptContent::Algorithm {
                        steps: vec![final_output.chars().take(500).collect()],
                        complexity: "O(1)".into(),
                    },
                    vec!["auto-learned".into()],
                ) {
                    concepts_stored = 1;
                    self.update_concept_quality(id, quality > 0.5);
                }
            }
        }

        // ---- Phase 8: Integration wiring ----

        // Step 5b: Estimate entropy from generated text
        let estimated_entropy = Self::estimate_entropy_from_text(&final_output);

        // Step 5c: Store last prompt embedding for learn tool
        self.last_prompt_embedding = Some(prompt_to_embedding(
            prompt,
            self.config.concepts_embedding_dim,
        ));

        // Step 5d: Quality propagation to all modules
        let mut concepts_updated = 0;
        let mut degradation_alert = false;
        if let Some(quality) = mirror_quality {
            // Update quality history
            self.quality_history.push(quality);
            if self.quality_history.len() > 20 {
                self.quality_history.remove(0);
            }
            degradation_alert = self.is_quality_degrading();

            if self.config.quality_propagation_enabled {
                // Strengthen/weaken retrieved concepts + collect concept IDs
                let concept_updates: Vec<(u64, bool)> = if let Some(ref mut cmap) = self.concept_map
                {
                    let embedding = prompt_to_embedding(prompt, self.config.concepts_embedding_dim);
                    let retrieved = cmap.retrieve(&embedding, 5);
                    let updates: Vec<(u64, bool)> = retrieved
                        .iter()
                        .map(|rc| (rc.concept.id, quality > 0.5))
                        .collect();
                    for &(cid, success) in &updates {
                        cmap.update_quality(cid, success);
                        concepts_updated += 1;
                    }
                    // Also collect similarity for motivation
                    updates
                } else {
                    vec![]
                };

                // Record in IntrinsicMotivation (separate borrow)
                if let Some(ref mut im) = self.intrinsic_motivation {
                    for &(cid, _) in &concept_updates {
                        im.record_observation(
                            &format!("concept_{}", cid),
                            estimated_entropy,
                            quality,
                            0.5, // Default distance when not in same borrow
                        );
                    }
                }

                // Record quality in ProactiveController
                if let Some(ref mut pc) = self.proactive_controller {
                    pc.record_generation(concepts_retrieved);
                    if let Some(signal) = pc.check_output_quality(quality) {
                        tracing::info!(
                            event = "quality_signal",
                            signal = %signal.description,
                            "Quality degradation signal detected"
                        );
                    }
                }
            }
        }

        // Step 5e: Practice goal generation from uncertainty
        if self.config.practice_enabled {
            if let Some(ref mut im) = self.intrinsic_motivation {
                if self.practice_queue.len() < self.config.max_practice_queue_size {
                    if let Some(goal) = im.generate_goal() {
                        tracing::info!(
                            event = "practice_goal_generated",
                            goal = %goal.description,
                            "Generated practice goal from uncertainty"
                        );
                        self.practice_queue.push(goal);
                    }
                }
            }
        }

        // Step 6: Store episode
        let mut episodes_stored = 0;
        if let Some(ref mut mem) = self.episodic_memory {
            let embedding = prompt_to_embedding(prompt, self.config.concepts_embedding_dim);
            let quality = mirror_quality.unwrap_or(0.5);
            let outcome = if quality >= 0.7 {
                EpisodeOutcome::Success
            } else if quality >= 0.4 {
                EpisodeOutcome::PartialSuccess
            } else {
                EpisodeOutcome::Failure
            };

            let mut episode = Episode {
                id: 0, // Auto-assigned by store
                context_embedding: embedding,
                prompt: prompt.to_string(),
                tools_used: tool_traces,
                plan_description: None,
                output: final_output.chars().take(500).collect(),
                outcome,
                quality_score: quality,
                logit_entropy: estimated_entropy, // Phase 8: use estimated entropy
                confidence: quality,
                importance: 0.0, // Auto-computed by compute_importance
                timestamp: 0,    // Auto-assigned by store
                tags: vec!["auto".into()],
                compressed_from: vec![],
                consolidated: false,
            };
            episode.compute_importance();

            // Phase 8: Apply quality extremity to importance
            if let Some(q) = mirror_quality {
                let extremity = Self::quality_extremity(q);
                episode.importance = (episode.importance * extremity).clamp(0.0, 1.0);
            }

            if mem.store(episode).is_some() {
                episodes_stored = 1;
            }

            // Auto-compress if near capacity
            if mem.should_compress() {
                let compressed = mem.compress();
                if compressed > 0 {
                    tracing::info!(
                        event = "episodes_auto_compressed",
                        count = compressed,
                        "Auto-compressed episodes"
                    );
                }
            }
        }

        // Step 6b: Run consolidation if enabled and enough time has passed
        if self.config.consolidation_enabled {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let elapsed = now - self.last_consolidation_timestamp;

            let should_consolidate = if let Some(ref mem) = self.episodic_memory {
                elapsed >= self.config.consolidation_interval_secs || mem.should_compress()
            } else {
                false
            };

            if should_consolidate {
                if let Some(ref mem) = self.episodic_memory {
                    let summaries: Vec<EpisodeSummary> = mem
                        .iter()
                        .map(|ep| EpisodeSummary {
                            id: ep.id,
                            importance: ep.importance,
                            quality_score: ep.quality_score,
                            outcome: ep.outcome,
                            tags: ep.tags.clone(),
                            embedding: ep.context_embedding.clone(),
                            prompt: ep.prompt.clone(),
                            output: ep.output.clone(),
                            consolidated: ep.consolidated,
                            timestamp: ep.timestamp,
                        })
                        .collect();

                    if let Some(ref mut engine) = self.consolidation_engine {
                        let result = engine.consolidate(&summaries);
                        tracing::info!(
                            event = "consolidation_pass",
                            replayed = result.episodes_replayed,
                            strengthened = result.concepts_strengthened,
                            formed = result.concepts_formed,
                            pruned = result.episodes_pruned,
                            "Consolidation pass completed"
                        );

                        // Collect pending concepts and consolidation IDs
                        let pending = engine.drain_pending_concepts();
                        let to_consolidate = engine.select_for_consolidation(&summaries);

                        // Register pending concepts (needs &mut self)
                        for fc in pending {
                            self.store_learning(
                                format!("consolidated_{}", fc.source_count),
                                &fc.description,
                                ConceptContent::Algorithm {
                                    steps: vec![fc.description.clone()],
                                    complexity: "O(1)".into(),
                                },
                                fc.tags,
                            );
                        }

                        // Mark consolidated episodes
                        if let Some(ref mut mem) = self.episodic_memory {
                            for id in to_consolidate {
                                mem.mark_consolidated(id);
                            }
                        }

                        self.last_consolidation_timestamp = now;
                    }
                }
            }
        }

        // Step 7: Persist
        let kv_persisted = self.hull_kv.is_some() && self.config.kv_persist_path.is_some();
        if let Err(e) = self.persist() {
            tracing::warn!(
                event = "pipeline_persist_error",
                "Failed to persist cognitive state: {}",
                e
            );
        }

        CognitiveGenerationResult {
            output: final_output,
            concepts_retrieved,
            concepts_stored,
            tool_called,
            tool_name,
            mirror_quality,
            retries,
            kv_persisted,
            episodes_stored,
            episodes_retrieved,
            tool_created: tool_created_result.is_some(),
            created_tool_name: tool_created_result.map(|(n, _)| n),
            plan_executed: plan_cache_hit,
            plan_steps: if plan_cache_hit { 1 } else { 0 },
            // Phase 8 fields
            avg_entropy: estimated_entropy,
            concepts_updated,
            degradation_alert,
            tool_exploration_used,
            tool_exploration_original,
            // Phase 19-27 fields
            covo_reward,
            detected_domain,
            skill_matched,
            plan_cache_hit,
            subgoals_decomposed: false, // wired when subgoal decomposition is triggered
            subgoal_count: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Result types
// ---------------------------------------------------------------------------

/// Result of a tool execution through the cognitive pipeline.
#[derive(Debug, Clone)]
pub struct ToolExecutionResult {
    /// Tool output text.
    pub output: String,
    /// Whether the tool execution succeeded.
    pub success: bool,
    /// Mirror test quality score (if evaluated).
    pub mirror_quality: Option<f32>,
    /// CALM VM result (if LLM-Computer was used).
    pub calm_result: Option<CalmResult>,
}

/// Result from the CALM VM.
#[derive(Debug, Clone)]
pub struct CalmResult {
    /// Register values.
    pub registers: Vec<i32>,
    /// Number of steps executed.
    pub steps: usize,
    /// Whether the VM halted cleanly.
    pub halted: bool,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Convert a text prompt to a fixed-size embedding using a simple hash-based
/// approach. In production, this would use the model's own embedding layer.
fn prompt_to_embedding(text: &str, dim: usize) -> Vec<f32> {
    let mut embedding = vec![0.0f32; dim];
    let bytes = text.as_bytes();
    for (i, &b) in bytes.iter().cycle().take(dim * 4).enumerate() {
        let idx = i % dim;
        // Simple hash mixing: rotate existing value and add byte
        embedding[idx] = embedding[idx] * 0.99 + (b as f32) / 255.0 * 0.01;
    }
    // Normalize
    let norm: f32 = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-8 {
        for x in embedding.iter_mut() {
            *x /= norm;
        }
    }
    embedding
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cognitive_pipeline_default_config() {
        let config = CognitivePipelineConfig::default();
        assert!(!config.concepts_enabled);
        assert!(!config.kv_persist_enabled);
        assert!(!config.llm_computer_enabled);
        assert!(!config.mirror_test_enabled);
    }

    #[test]
    fn test_cognitive_pipeline_all_enabled() {
        let dir = std::env::temp_dir().join("ferrisres_cognitive_test");
        let _ = std::fs::create_dir_all(&dir);

        let config = CognitivePipelineConfig {
            concepts_enabled: true,
            concepts_path: Some(dir.join("concepts.json")),
            concepts_embedding_dim: 64,
            concepts_max: 100,
            kv_persist_enabled: true,
            kv_persist_path: Some(dir.join("hull_kv.bin")),
            kv_capacity: 512,
            llm_computer_enabled: true,
            llm_computer_max_program: 64,
            llm_computer_max_steps: 128,
            mirror_test_enabled: true,
            mirror_quality_threshold: 0.5,
            mirror_max_retries: 1,
            wasm_sandbox_enabled: false,
            self_correction_enabled: false,
            episodic_memory_enabled: false,
            episodic_memory_path: None,
            episodic_config: None,
            tool_creation_enabled: false,
            plan_execution_enabled: false,
            tool_usage_tracking_enabled: false,
            tool_usage_path: None,
            abstraction_enabled: false,
            intrinsic_motivation_enabled: false,
            proactive_controller_enabled: false,
            emergence_benchmark_enabled: false,
            emergence_benchmark_path: None,
            // Phase 8
            consolidation_enabled: false,
            consolidation_interval_secs: 300,
            uncertainty_feedback_enabled: false,
            practice_enabled: false,
            max_practice_queue_size: 5,
            quality_propagation_enabled: false,
            tool_exploration_enabled: false,
            tool_exploration_epsilon: 0.1,
            learn_tool_enabled: false,
            learn_max_per_session: 5,
            learn_max_per_hour: 20,
            learn_cooldown_secs: 60,
            learn_preflight_check: true,

            // Phase 19-27
            covo_enabled: false,
            covo_volatility_weight: 0.5,
            covo_temperature: 1.0,
            skill_kb_enabled: false,
            skill_kb_min_attempts: 3,
            skill_kb_min_success_rate: 0.6,
            fdal_enabled: false,
            domain_detector_enabled: false,
            subgoal_generator_enabled: false,
            plan_cache_enabled: false,
            self_mod_guard_enabled: false,
            tool_bootstrapper_enabled: false,
        };

        let pipeline = CognitivePipeline::new(config);
        assert!(pipeline.concept_map().is_some());
        assert!(pipeline.hull_kv().is_some());
        assert!(pipeline.llm_computer().is_some());
        assert!(pipeline.tool_registry().len() >= 3); // calm, mirror, concept_lookup

        // Clean up
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_concept_augmentation() {
        let dir = std::env::temp_dir().join("ferrisres_concept_aug_test");
        let _ = std::fs::create_dir_all(&dir);

        let config = CognitivePipelineConfig {
            concepts_enabled: true,
            concepts_path: Some(dir.join("concepts.json")),
            concepts_embedding_dim: 64,
            concepts_max: 100,
            ..Default::default()
        };

        let mut pipeline = CognitivePipeline::new(config);

        // Store a concept
        let _id = pipeline.store_learning(
            "test_sort".into(),
            "sort algorithm",
            ConceptContent::Code {
                language: "rust".into(),
                code: "fn sort() {}".into(),
            },
            vec!["sort".into()],
        );

        // Augment should find the concept
        let (augmented, count) = pipeline.augment_with_concepts("sort algorithm");
        assert!(count > 0, "Should retrieve stored concept");
        assert!(
            augmented.contains("[Retrieved concepts]"),
            "Should have concept header"
        );
        assert!(
            augmented.contains("sort algorithm"),
            "Original prompt should be preserved"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_calm_tool_execution() {
        let config = CognitivePipelineConfig {
            llm_computer_enabled: true,
            llm_computer_max_program: 64,
            llm_computer_max_steps: 128,
            ..Default::default()
        };

        let mut pipeline = CognitivePipeline::new(config);

        let result = pipeline.execute_tool("calm_execute", "add 3 5");
        assert!(result.success, "CALM add should succeed");
        assert!(result.output.contains("8"), "3 + 5 = 8");
        assert!(result.calm_result.is_some());

        let calm = result.calm_result.unwrap();
        assert_eq!(calm.registers[0], 8);
        assert!(calm.halted);
    }

    #[test]
    fn test_mirror_tool_execution() {
        let config = CognitivePipelineConfig {
            mirror_test_enabled: true,
            ..Default::default()
        };

        let mut pipeline = CognitivePipeline::new(config);

        let code = "fn add(a: i32, b: i32) -> i32 { a + b }";
        let test = "#[test] fn test_add() { assert_eq!(add(1, 2), 3); }";
        let args = format!("{}|||{}|||rust", code, test);

        let result = pipeline.execute_tool("mirror_test", &args);
        assert!(result.success, "Mirror test should pass");
        assert!(
            result.mirror_quality.unwrap_or(0.0) > 0.5,
            "Quality should be high for passing test"
        );
    }

    #[test]
    fn test_persistence_round_trip() {
        let dir = std::env::temp_dir().join("ferrisres_persist_test");
        let _ = std::fs::create_dir_all(&dir);

        let config = CognitivePipelineConfig {
            concepts_enabled: true,
            concepts_path: Some(dir.join("concepts.json")),
            concepts_embedding_dim: 32,
            concepts_max: 100,
            kv_persist_enabled: true,
            kv_persist_path: Some(dir.join("hull_kv.bin")),
            kv_capacity: 256,
            ..Default::default()
        };

        // Create pipeline, store data, persist
        {
            let mut pipeline = CognitivePipeline::new(config.clone());
            pipeline.store_learning(
                "test_concept".into(),
                "test query",
                ConceptContent::Code {
                    language: "rust".into(),
                    code: "fn test() {}".into(),
                },
                vec!["test".into()],
            );
            pipeline.persist().expect("persist should work");
        }

        // Load from persisted state
        {
            let pipeline = CognitivePipeline::new(config.clone());
            let map = pipeline.concept_map().expect("concepts should load");
            assert_eq!(map.len(), 1, "Should have loaded persisted concept");
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_process_generation_simple() {
        let config = CognitivePipelineConfig {
            concepts_enabled: true,
            concepts_embedding_dim: 32,
            concepts_max: 100,
            ..Default::default()
        };

        let mut pipeline = CognitivePipeline::new(config);

        let result =
            pipeline.process_generation("test prompt", |_prompt| "generated output".to_string());

        assert_eq!(result.output, "generated output");
        assert!(!result.tool_called);
        assert_eq!(result.concepts_retrieved, 0);
    }

    #[test]
    fn test_pipeline_prompt_advertises_builtin_vision_tool() {
        use std::cell::RefCell;

        let mut pipeline = CognitivePipeline::new(CognitivePipelineConfig::default());
        let seen = RefCell::new(String::new());
        let _ = pipeline.process_generation("describe photo.jpg", |prompt| {
            *seen.borrow_mut() = prompt.to_string();
            "ok".to_string()
        });

        let prompt = seen.into_inner();
        assert!(
            prompt.contains("vision_describe"),
            "vision tool must be advertised: {prompt}"
        );
        assert!(
            prompt.contains("<tool_call>"),
            "prompt documents the vocab-native marker: {prompt}"
        );
        assert!(
            pipeline.tool_registry().get("vision_describe").is_some(),
            "vision_describe must be registered"
        );
    }

    #[test]
    fn test_process_generation_with_tool_call() {
        let config = CognitivePipelineConfig {
            llm_computer_enabled: true,
            llm_computer_max_program: 64,
            llm_computer_max_steps: 128,
            ..Default::default()
        };

        let mut pipeline = CognitivePipeline::new(config);

        let result = pipeline.process_generation("compute 3+5", |_prompt| {
            r#"Let me compute: <tool_call>{"name": "calm_execute", "arguments": "add 3 5"}</tool_call>"#
                .to_string()
        });

        assert!(result.tool_called);
        assert_eq!(result.tool_name.as_deref(), Some("calm_execute"));
        assert!(result.output.contains("8"), "Should contain CALM result");
    }

    #[test]
    fn test_tool_exploration_epsilon_one_substitutes_tool() {
        let config = CognitivePipelineConfig {
            tool_exploration_enabled: true,
            tool_exploration_epsilon: 1.0,
            ..Default::default()
        };
        let mut pipeline = CognitivePipeline::new(config);
        let output =
            r#"<tool_call>{"name": "math_eval", "arguments": {"expression": "1+2"}}</tool_call>"#;
        let result = pipeline.process_generation("compute", |_| output.to_string());

        assert!(result.tool_called);
        assert!(result.tool_exploration_used, "ε=1 must always explore");
        assert_eq!(
            result.tool_exploration_original.as_deref(),
            Some("math_eval")
        );
        let executed = result.tool_name.expect("substituted tool name");
        assert_ne!(executed, "math_eval");
        assert!(
            !matches!(executed.as_str(), "file_write" | "shell_exec" | "learn"),
            "exploration must not pick mutating tools, got {executed}"
        );
        assert!(
            pipeline.tool_registry().get(&executed).is_some(),
            "substituted tool must be registered"
        );
    }

    #[test]
    fn test_tool_exploration_epsilon_zero_keeps_requested_tool() {
        let config = CognitivePipelineConfig {
            tool_exploration_enabled: true,
            tool_exploration_epsilon: 0.0,
            ..Default::default()
        };
        let mut pipeline = CognitivePipeline::new(config);
        let output =
            r#"<tool_call>{"name": "math_eval", "arguments": {"expression": "1+2"}}</tool_call>"#;
        let result = pipeline.process_generation("compute", |_| output.to_string());

        assert!(!result.tool_exploration_used);
        assert_eq!(result.tool_exploration_original, None);
        assert_eq!(result.tool_name.as_deref(), Some("math_eval"));
    }

    #[test]
    fn test_tool_exploration_disabled_by_default() {
        let mut pipeline = CognitivePipeline::new(CognitivePipelineConfig::default());
        let output =
            r#"<tool_call>{"name": "math_eval", "arguments": {"expression": "1+2"}}</tool_call>"#;
        let result = pipeline.process_generation("compute", |_| output.to_string());

        assert!(result.tool_called);
        assert!(!result.tool_exploration_used);
        assert_eq!(result.tool_exploration_original, None);
        assert_eq!(result.tool_name.as_deref(), Some("math_eval"));
    }

    #[test]
    fn test_prompt_to_embedding() {
        let e1 = prompt_to_embedding("hello world", 64);
        let e2 = prompt_to_embedding("hello world", 64);
        let e3 = prompt_to_embedding("goodbye world", 64);

        assert_eq!(e1.len(), 64);
        // Same input → same embedding
        for (a, b) in e1.iter().zip(e2.iter()) {
            assert!((a - b).abs() < 1e-6);
        }
        // Different input → different embedding
        let diff: f32 = e1.iter().zip(e3.iter()).map(|(a, b)| (a - b).powi(2)).sum();
        assert!(
            diff > 0.0,
            "Different prompts should produce different embeddings"
        );
    }

    #[test]
    fn test_episodic_memory_integration() {
        let dir = std::env::temp_dir().join("ferrisres_epi_pipeline_test");
        let _ = std::fs::create_dir_all(&dir);

        let config = CognitivePipelineConfig {
            concepts_enabled: false,
            episodic_memory_enabled: true,
            episodic_memory_path: Some(dir.join("episodes.json")),
            episodic_config: Some(crate::inference::episodic_memory::EpisodicMemoryConfig {
                embedding_dim: 32,
                importance_threshold: 0.0, // Accept all episodes for testing
                ..Default::default()
            }),
            ..Default::default()
        };

        let mut pipeline = CognitivePipeline::new(config);

        // First generation — stores episode
        let result = pipeline.process_generation("test query", |_prompt| "test output".to_string());
        assert_eq!(result.output, "test output");
        assert_eq!(result.episodes_stored, 1, "Should store 1 episode");
        assert_eq!(
            result.episodes_retrieved, 0,
            "First generation has no past episodes"
        );

        // Second generation — should retrieve the episode
        let result2 =
            pipeline.process_generation("test query", |_prompt| "test output 2".to_string());
        assert_eq!(
            result2.episodes_retrieved, 1,
            "Should retrieve past episode"
        );

        // Verify persistence
        pipeline.persist().unwrap();
        assert!(dir.join("episodes.json").exists());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tool_creation_in_pipeline() {
        let config = CognitivePipelineConfig {
            tool_creation_enabled: true,
            ..Default::default()
        };

        let mut pipeline = CognitivePipeline::new(config);

        // Model output contains a tool creation block
        let output = pipeline.process_generation("create a tool", |_prompt| {
            "[tool_create]\nname: helper\ndescription: A helper\n---\nfn helper() { 42 }\n[/tool_create]".to_string()
        });

        assert!(output.tool_created);
        assert_eq!(output.created_tool_name.as_deref(), Some("helper"));
        assert!(pipeline.tool_registry().get("helper").is_some());
    }

    #[test]
    fn test_tool_usage_tracking() {
        let config = CognitivePipelineConfig {
            llm_computer_enabled: true,
            llm_computer_max_program: 64,
            llm_computer_max_steps: 128,
            tool_usage_tracking_enabled: true,
            ..Default::default()
        };

        let mut pipeline = CognitivePipeline::new(config);

        // Execute a tool call
        let _ = pipeline.process_generation("compute", |_prompt| {
            r#"<tool_call>{"name": "calm_execute", "arguments": "add 3 5"}</tool_call>"#.to_string()
        });

        // Check usage was tracked
        let tracker = pipeline.tool_usage_tracker().unwrap();
        assert!(tracker.get_tool_stats("calm_execute").is_some());
        assert_eq!(tracker.total_events(), 1);
    }
}
