# Changelog

All notable changes to AutoRL-Agent will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned for Phase 2-2
- Unity ML-Agents adapter
- Isaac Gym adapter

### Planned for Phase 3
- Hyperparameter auto-tuning
- Catastrophic forgetting prevention
- Advanced evaluation metrics
- pip package distribution

## [0.3.0] - 2025-12-07

### Added - Phase 3 (Dynamic Network Configuration)

#### Brain Layer Extensions
- **NetworkArchitectDesigner**: New module to design neural network architecture using LLM
  - Analyzes task complexity, observation space, and action space
  - Recommends optimal algorithm (PPO), network architecture (hidden layers), activation function, and learning rate
  - JSON-based output parsing with validation and default fallback

#### Execution Layer Extensions
- **RLExecutor**: Extended to accept dynamic network configuration
  - Supports custom network architectures (net_arch)
  - Supports various activation functions (tanh, relu, elu, leaky_relu, sigmoid)
  - Dynamic learning rate adjustment

#### Orchestrator Layer Extensions
- **AutoRLManager**: Integrated NetworkArchitectDesigner into the autonomous loop
  - Designs network configuration at the start of each task
  - Saves successful network configurations to the knowledge base

#### Testing
- Added unit tests for NetworkArchitectDesigner (5 tests)
- Verified integration with existing components (60 total tests passing)

## [0.2.0] - 2025-12-07

### Added - Phase 2-1 Complete (MuJoCo Support)

#### Abstraction Layer Extensions
- **MuJoCoAdapter**: Universal adapter for MuJoCo environments
  - Support for Hopper-v4, Walker2d-v4, HalfCheetah-v4
  - YAML-based configuration system for flexible environment mapping
  - Automatic derived variable calculation
  - Handles both `velocity_x` and `torso_velocity_x` naming conventions
- **AdapterFactory**: Automatic adapter selection based on environment name
  - Case-insensitive environment name matching
  - Version number handling (e.g., -v1, -v4)
  - Custom adapter registration support
  - `create_adapter()` convenience function

#### Examples
- `mujoco_hopper_example.py`: Comprehensive MuJoCo Hopper example
  - Demo mode with pre-defined reward function
  - LLM mode for automatic reward generation
  - Compare mode to test multiple environments
  - Hopper-specific reward function design

#### Testing
- 25 new tests for Phase 2
  - 11 tests for MuJoCoAdapter
  - 14 tests for AdapterFactory
- **Total: 55 tests, all passing (100% success rate)**

#### Documentation
- Updated `README.md` with Phase 2 content
  - AdapterFactory usage examples
  - Supported environments list
  - MuJoCo installation instructions
- Updated development roadmap
- `PHASE2_MULTI_SIMULATOR.md`: Phase 2 design document

#### Dependencies
- Added `pyyaml>=6.0`
- Added `mujoco>=2.3.0`
- Added `gymnasium[mujoco]>=0.29.0`

### Performance
- MuJoCo Hopper: Successfully learns forward hopping
- Test execution: <2 seconds for all 55 tests

### Statistics
- Total lines of code: ~3,500 (+1,200 from Phase 1)
- Number of modules: 17 (+3 from Phase 1)
- Number of test cases: 55 (+25 from Phase 1)
- Supported environments: 4 (CartPole + 3 MuJoCo)

## [0.1.0] - 2025-12-07

### Added - Phase 1 Complete

#### Core Architecture
- **4-Layer Architecture**: Brain, Orchestrator, Adapter, Executor layers
- **LLM Integration**: Support for Google Gemini and OpenAI APIs
- **Semantic Adapter Pattern**: Simulator-agnostic abstraction layer
- **Dynamic Reward Injection**: Safe execution of LLM-generated reward functions

#### Brain Layer (LLM Interface)
- `LLMClient`: Abstract base class for LLM providers
- `GeminiClient`: Google Gemini API integration
- `OpenAIClient`: OpenAI API integration
- `Planner`: Goal decomposition into curriculum
- `Coder`: Reward function code generation
- `Evaluator`: Training result evaluation and feedback

#### Orchestrator Layer
- `AutoRLManager`: Main controller for Plan-Code-Train-Eval loop
- Progress tracking and knowledge base management
- Automatic retry mechanism with feedback

#### Abstraction Layer
- `SemanticAdapter`: Abstract base class for environment adapters
- `CartPoleAdapter`: CartPole-v1 environment adapter with derived variables

#### Execution Layer
- `DynamicRewardWrapper`: Gym wrapper for dynamic reward injection
- `RLExecutor`: RL training engine using Stable Baselines 3
- Security checks for LLM-generated code
- Checkpoint save/load functionality

#### Testing
- 30 comprehensive unit tests
- Mock-based testing for LLM independence
- Test coverage: 55% overall, 90%+ for core modules
- All tests passing (100% success rate)

#### Examples and Tools
- `cartpole_example.py`: Demo mode and LLM mode examples
- `visualize_cartpole.py`: Visualization tool for trained models
- Demo mode: LLM-free quick testing with predefined reward functions

#### Documentation
- `README.md`: Project overview and quick start
- `PROJECT_STRUCTURE.md`: Detailed architecture documentation
- `IMPLEMENTATION_SUMMARY.md`: Phase 1 completion summary
- `VISUALIZATION_GUIDE.md`: Guide for model visualization
- `PHASE3_DYNAMIC_NETWORK_DESIGN.md`: Phase 3 feature design
- `CONTRIBUTING.md`: Contribution guidelines

#### Development Tools
- `.gitignore`: Comprehensive ignore patterns
- `requirements.txt`: Python dependencies
- `setup.py`: Package configuration
- Git repository initialization

### Performance
- CartPole demo: Average 254 steps (17x better than random agent)
- Training time: ~10 seconds for 10,000 timesteps
- Test execution: <2 seconds for all 30 tests

### Statistics
- Total lines of code: ~2,300
- Number of modules: 14
- Number of test cases: 30
- Documentation pages: 6

### Security
- Restricted namespace for code execution
- Dangerous keyword detection (import, exec, eval, open, __)
- Safe globals with limited built-in functions
- Error handling and fallback mechanisms

## [0.0.0] - 2025-12-07

### Initial
- Project initialization
- Design document (`autorl-agent.md`)
- Architecture planning

---

## Version History

- **0.3.0** (2025-12-07): Phase 3 - Dynamic Network Configuration
- **0.2.0** (2025-12-07): Phase 2-1 complete - MuJoCo support
- **0.1.0** (2025-12-07): Phase 1 complete - Prototype with CartPole
- **0.0.0** (2025-12-07): Project initialization

## Future Versions

- **0.4.0**: Phase 3 - Advanced autonomy features (Hyperparameter tuning)
- **1.0.0**: Production-ready release with pip distribution
