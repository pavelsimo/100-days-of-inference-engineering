# 100 days of Inference Engineering

<!-- day-index:start -->
<details markdown="1">
<summary><strong>Table of contents</strong></summary>

| Day&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; | Topics |
| --- | --- |
| [Day 1](#day-1) | inference engineering overview, open models, and the inference stack |
| [Day 2](#day-2) | inference requirements, model selection, fine-tuning and distillation, and performance metrics |
| [Day 3](#day-3) | neural networks, prefill and decode, attention, and mixture of experts |
| [Day 4](#day-4) | image and video generation, arithmetic intensity, and attention optimizations |
| [Day 5](#day-5) | gpu hardware, memory bandwidth, interconnects, and local inference |
| [Day 6](#day-6) | cuda libraries, kernel fusion, pytorch, and inference runtimes |
| [Day 7](#day-7) | inference engines, nvidia dynamo, benchmarking, and profiling |
| [Day 8](#day-8) | quantization, scale factors, numerical formats, and quality evaluation |
| [Day 9](#day-9) | speculative decoding, draft models, and medusa, eagle, and n-gram drafting |
| [Day 10](#day-10) | kv and prefix caching, cache offloading and routing, and long contexts |
| [Day 11](#day-11) | model parallelism: pipeline, tensor, and expert parallelism |
| [Day 12](#day-12) | prefill-decode disaggregation, conditional and dynamic variants, and deployment tradeoffs |
| [Day 13](#day-13) | vision-language models, visual tokens, video inputs, and omni models |
| [Day 14](#day-14) | embedding models, matryoshka representations, quantization, and batching |
| [Day 15](#day-15) | speech recognition with whisper, streaming and vad, long audio, and diarization |
| [Day 16](#day-16) | text-to-speech models, audio tokens, real-time streaming, and speech-to-speech models |
| [Day 17](#day-17) | image generation performance, kernel selection and compilation, and prompt guidance |
| [Day 18](#day-18) | video generation, attention optimizations, caching and quantization, and context parallelism |
| [Day 19](#day-19) | containerization, docker dependencies, and nvidia nims |
| [Day 20](#day-20) | kubernetes autoscaling, utilization and traffic signals, batching, and cold starts |
| [Day 21](#day-21) | request routing, queues, scaling to zero, and multi-model pipelines |
| [Day 22](#day-22) | multi-cloud gpu capacity, global routing, reliability, and security and compliance |
| [Day 23](#day-23) | inference testing, blue-green and canary deployments, cost estimation, and monitoring |
| [Day 24](#day-24) | inference clients, connection reuse, asynchronous jobs, and streaming protocols |
| [Day 25](#day-25) | introduction to cuda for llms and when to write custom kernels |
| [Day 26](#day-26) | host and device execution, cpu versus gpu architecture, cuda kernels, and simd versus simt |
| [Day 27](#day-27) | gpu memory hierarchy, optimization levels, and workloads suited to gpus |
| [Day 28](#day-28) | cuda program structure, vector addition, thread indexing, and latency versus throughput |
| [Day 29](#day-29) | grids, blocks and threads, launch dimensions, bounds checks, and multidimensional indexing |
| [Day 30](#day-30) | naive cuda kernels, cpu reference checks, matrix transpose, and gemm |
| [Day 31](#day-31) | numerically stable softmax, convolutions, and max pooling |
| [Day 32](#day-32) | mnist mlp baseline, kaiming he initialization, and cross-implementation verification |
| [Day 33](#day-33) | pytorch mnist implementation, normalization, sgd training, and evaluation |
| [Day 34](#day-34) | neural network structure, backpropagation, linear-layer gradients, and gradient monitoring |
| [Day 35](#day-35) | numpy mlp implementation, reshaping and broadcasting, stable softmax, and the backward pass |
| [Day 36](#day-36) | c mnist implementation, memory and data loading, softmax, and matrix multiplication |
| [Day 37](#day-37) | cuda mnist implementation, host-device transfers, kernel launches, and error checking |
| [Day 38](#day-38) | cublas, cudnn and cutlass, matrix layouts, and optimized mnist training |
| [Day 39](#day-39) | pytorch cuda extensions, c++ bindings, device guards, and contiguous tensors |
| [Day 40](#day-40) | character tokenization, transformer components, and batch, token and embedding dimensions |
| [Day 41](#day-41) | decoder architecture, scaled dot-product attention, causal masking, and gemm versus gemv |
| [Day 42](#day-42) | pytorch attention heads, q/k/v projections, causal buffers, and the attention forward pass |
| [Day 43](#day-43) | pytorch multihead attention, tensor concatenation, and feedforward networks |
| [Day 44](#day-44) | pytorch transformer blocks, layer normalization, residual connections, and token and position embeddings |
| [Day 45](#day-45) | pytorch transformer forward pass, broadcasting position embeddings, and reshaping logits and targets for cross-entropy loss |
| [Day 46](#day-46) | autoregressive decoding, gemm versus gemv, and per-head kv caching in pytorch multihead attention |
| [Day 47](#day-47) | kv caching in pytorch decoder blocks, token positions, prompt prefill, and single-token decoding |
| [Day 48](#day-48) | mixture of experts (moe), active parameters in qwen3-235b-a22b, and top-k routing |
| [Day 49](#day-49) | moe feed-forward layers in pytorch, per-token routing, and weighted sums of expert outputs |
| [Day 50](#day-50) | performance baselines, cuda kernel profiling with nsight compute, and application timelines with nsight systems |
| [Day 51](#day-51) | arithmetic intensity of gemv and gemm, memory-bound versus compute-bound kernels |
| [Day 52](#day-52) | naive cuda gemv, warps, and coalesced versus strided memory access |
| [Day 53](#day-53) | coalesced cuda gemv, one warp per row, and sum reduction with warp shuffles |
| [Day 54](#day-54) | profiling naive and coalesced gemv with nsight compute, l1/tex and dram throughput, and the impact of block size on performance |
| [Day 55](#day-55) | cuda gemv with multiple warps per row, block-level sum reduction with shared memory, and thread synchronization |
| [Day 56](#day-56) | vectorized cuda gemv, loading four floats at a time with float4, and 16-byte alignment |
| [Day 57](#day-57) | benchmarking cuda gemv kernels against cublas, dram throughput, and memory bandwidth limits |
| [Day 58](#day-58) | naive and online softmax in cuda, numerical stability, and rescaling the running sum when the maximum changes |
| [Day 59](#day-59) | online softmax in cuda with one block per row, coalesced reads, and max and sum reductions in shared memory |
| [Day 60](#day-60) | cuda softmax with warp shuffles and float4 loads and stores, benchmarking against cudnn, and memory bandwidth limits |
| [Day 61](#day-61) | layernorm vs batchnorm, naive cuda layernorm with one thread per row, and uncoalesced memory access |
| [Day 62](#day-62) | block-per-row layernorm in cuda, warp shuffles, and shared memory reductions across warps |
| [Day 63](#day-63) | warp-per-row layernorm in cuda, multiple warps per block, sm occupancy, and broadcasting sums with `__shfl_sync` |
| [Day 64](#day-64) | profiling three cuda layernorm kernels with nsight compute, sm occupancy, and dram bandwidth limits |
| [Day 65](#day-65) | top-k routing in moe, a single-threaded cuda kernel, and repeated scans for the highest remaining score |

</details>
<!-- day-index:end -->

### Day 1

- today i read chapter 0 of Inference Engineering. some of the learnings below:

- apparently we have time... inference engineering is still in its infancy. huge potential, still a young field. used to be a pretty niche field (around 3 years ago).

- the book explained a trend starting around 2024 when open models started to catch up with the frontier. you might remember deepseek v3 and r1 crashing ai stocks :)

- since open models are becoming better and better, "many" companies are actively swapping out closed models and fine-tuning open ones for domain specific tasks.

- a production "ready" inference stack have both runtime and infrastructure optimizations, also tools for helping developers deal with the complexity and stay productive...

    ![Inference Stack](images/inference-stack.png)

    ![Runtime Layer](images/runtime-layer.png)

### Day 2

- today i read chapter 1 of Inference Engineering. compared to yesterday chapter there is a lot of important stuff on this one, i tried my best to extract the main points. 

- there is not one fit all for inference, an inference services must be specialized for the demands of their workloads. thus it's important to know: model requirements, app. interface, latency budgets, unit economics and usage patterns.

    ![Inference System Requirements](images/inference-system-requirements.png)

- there are two ways to add ai to your app: shared inference or dedicated deployment.

    ![Add AI to your App](images/add-ai-to-your-app.png)

- if you're building ai product and you have no idea of your workload will be, start with pay-per-token API, something like OpenRouter (shared inference). 

- one of the most important decisions is which model you choose to work with. smaller models tend to be cheaper and faster to run. so before you go all crazy on speculative decoding keep that in mind... check if a smaller model can get the job done.

- on evals, the book mentioned the ongoing industry benchmark-maxxing that is going on and how those tests are being gamed to make a model looks good... also on the importance of having application evals tailor to your app. the latter is a must have!

- the book defines fine-tuning as taking a foundation model and re-targeting it to different use case. fine-tuning benefits from tasks when the scope is small, for example text2sql. important fine-tuning does not changes the model architecture only the weights.

- destillation on the otherhand preserves the behavior of a large model in a smaller, more efficient model, and thus changes the architecture. 

- learned a bunch of metrics: time to first token (TTFT), perceived and total tokens per second (TPS), iter-token latency (ITL), also the important of consider latency percentiles while measuring those.

    ![LLM Performance Metrics](images/llm-performance-metrics.png)


### Day 3

- today i read chapter 2 of Inference Engineering. there's a lot to cover, so i'm splitting this chapter into two posts. one today and one tomorrow. that way i can keep the post in a "manageable" size without leaving too much content out.

- the chapter starts with a high-level intro to neural networks in section 2.1. some of it was familiar, but still a good refresher... section 2.2 then builds on that with the basics of inference, attention, and MoE.

- transfomers have become the foundation of generative AI. as you might know there are not exclusive to LLMs, they power every modality: voice, image, video, etc. 

- two important transformer-based models: autoregressive token generation and iterative denoising.

- neural networks have nodes (neurons). a group of nodes is called a layer. there are three types of layers: input layer, hidden layer, and output layer.

- the book explains matmul is a core operation for linear layers, and why stacking linear layers alone collapses into a single layer with all matrices combined together.

- activations like ReLU add nonlinearity so the network can learn more complex patterns. basically break linearity to allow for multi-layer neural networks.

- as you probably heard by now, LLMs typically produce tokens autoregressively. this means they produce new tokens one at a time based on every previous token.

    ![Neural Network Basics](images/neural_network_basics.png)

- the book explained the two phases of inference: prefill and decode. in prefill we process the prompt and cache its keys and values. decode then uses that cache to generate tokens one at a time.

- the inference process can be nudged by configuration arguments such as: temperature, top-k and top-p.

- there are two main types of attention: self-attention and cross-attention. self-attention is when tokens pay attention to other tokens in the same sequence (that's what happens in LLMs). cross-attention is when one sequence pays attention to another, like image features looking at a text prompt while generating an image.

    ![Attention](images/attention.png)

- the book also explains mixture of experts (MoE) architecture optimization. the idea is that inside the neural network, some layers have several smaller networks called "experts". when generating an answer a router picks just a few of those experts to process each token. that way, the model can have more parameters without using all of them for every token, which saves computation. 

- you may have seen this in some qwen model names, for example: Qwen3-235B-A22B. here A22B means 22B active parameters per token, out of 235B total parameters.

    ![LLM Inference Mechanics](images/llm_inference_mechanics.png)

    ![LLM Architecture](images/llm_architecture.png)

### Day 4

- yesterday we read chapter 2 but we couldn't fit everything into the Day 3 post, so here are the missing notes.

- text-to-image models take a text prompt and create an image from it.

- these models usually work as pipelines made up of multiple models.

- those pipelines typically have three essential components.

- the first is a text encoder, which turn the prompt into an internal representation the model can understand.

- the second is the denoising model, which is kind of the meat of the whole process, because it starts with random noise in latent space and gradually refines it based on the input prompt.

- the third is the variational autoencoder (VAE), whose decoder converts the result from latent space back into pixel space.

- if you're wondering what latent space is, think of it as a compressed representation of the data, in this case the image. images usually have a lot of pixels... which can add extra computation, so using latent space helps avoid that overhead.

- most of the time in this pipeline goes into denoising. few-step models can reduce the number of steps to generate images faster, but at the cost of losing some output quality. 

- image generation is usually controlled with several parameters, such as prompt, negative prompt, number of steps, guidance scale, and image size.

    ![Image Generation Arguments](images/image-generation-args.png)

- video generation works in a similar way, but with a sequence of frames instead of a single image.

- many video diffusion models process a whole clip in latent space, so longer clips need more memory and compute. that's one reason many video generation tools only let you generate short clips at a time.

    ![Image Generation](images/image-generation.png)

- metrics like ops:byte ratio and arithmetic intensity, together with the roofline model, are really helpful to figure out whether our program is memory bound or compute bound.

    ![Ops:Byte Ratio and Arithmetic Intensity](images/ops_byte_arithmetic_intensity.png)

    ![GPU Bottlenecks](images/gpu_bottlenecks.png)

- "normal" attention has quadratic compute cost during prefill, which can make long prompts expensive to process...

- there are two main ways to speed attention. first, improve the implementation without changing the attention computation, like flash attention and paged attention, or change the algorithm to scale better at a possible cost to quality... like sliding window attention, linear attention or replacing attention with state-space models like mamba.

    ![Optimizing Attention](images/optimizing_attention.png)

### Day 5

- today i read chapter 3 of Inference Engineering. this chapter is all about hardware! 

- three types of gpus in the market. data center gpus (B200), workstation gpus (NVIDIA RTX Pro 6000), personal computing gpus (NVIDIA GeForce RTX 5090).

- it is not hard to guess that data center gpus offer the highest performance, but they really shine when it comes to high-bandwidth gpu-to-gpu interconnection.

    ![GPUs for Inference](images/gpus_for_inference.png)

- the book showcases the main differences between cpus and gpus. basically gpus are optimized for throughput, while cpus for latency.

- in gpus the term "core" have a different meaning than in cpus. here could be either: cuda cores (scalars), tensor cores (matrices), sfus (sin, cos, log).

- as an inference engineer, it helps to have a strong mental model of what is going on in the gpu.

- compute is measured in flops (floating point operations per second). spec sheet often mentioned two measurements for tensor core compute: dense and sparse.

- dense is the raw floating-point ops/sec.

- sparse is for tensors where half of the values are 0, and tensor cores can skip multiplication by 0.

- compute is the bottleneck for llm prefill and for image/video generation. if you are selecting hardware, keep that in mind. memory bandwidth is the bottleneck for llm decode, so if you pick a gpu and want to generate more tok/sec, select the one with higher memory bandwidth.

- the "v" in vram stands for "video", and that is related to the original usage of gpus.

- vram for datacenter gpus usually comes in the form of hbm3, hbm3e or hbm4.

- in gpus, we can also find static ram (sram), which is an on-chip memory usually in the kb to mb range.

    ![Inside a GPU](images/inside_a_gpu.png)

- if you compare it with software, hardware interactions are slow. shipping gpus involves building something in the "real" world.

- gpu names have two parts `letter - number`, for example B200, H100, etc. the letter is the architecture generation, and those are usually inspired by scientist names, for example blackwell is named after mathematician david blackwell. the number is used to identify the particular model within the generation.

- nvidia releases a new gpu architecture every one to two years.

- rubin is the next architecture from nvidia, and after that feynman.

- nvidia is also going into cpus with "grace". the major advantage of grace is a much higher-bandwidth connection between cpu and gpu.

    ![NVIDIA GPU Architectures](images/nvidia_gpu_archs.png)

- the atomic unit for gpu allocation in the cloud is the "instance".

- basically, an instance is a fancy word for a "virtual machine" that bundles together gpus, cpus, memory, storage, networking, and interconnect.

- by interconnect, i mean the physical gpu-to-gpu and node-to-node connections that let you run multiple gpus at once.

- usually, models are too big to run on a single gpu, and it is not rare to need between 2-8 (even more) gpus to run a large model like deepseek.

- for those connections, gpus can be connected via two systems: NVLink (one-to-one) or NVSwitch (all-to-all).

- for node-to-node communication, the standard for nvidia gpus is infiniband, which competes with ethernet.

- sometimes you run into the opposite problem, where the gpu is too big for the model. so instead of falling back to older gpus, you can use multi-instance gpu, which helps you split a gpu into multiple slices.

![Cloud GPU instances](images/cloud_gpu_instances.png)

- finally, the book also touches briefly on local inference and its advantages: zero network latency, independence, privacy, and cost.

- some of the disadvantages include hardware capabilities, thermal constraints, fragmented support, and battery life.

![Beyond NVIDIA](images/beyond_nvidia.png)

![Local Inference](images/local_inference.png)

### Day 6

- today i read chapter 4 of Inference Engineering. this chapter is about software, and is a bit too long... i'm splitting it up. here is the first half:

- nvidia is basically the king of the jungle in the inference space.

- some of the key players in the space are nvidia (CUDA, Dynamo), hugging face (transformers, diffusers), the linux foundation (PyTorch, vLLM), and lmsys org (SGLang).

    ![Inference Software Stack](images/the_inference_software_stack.png)

- cuda is nvidia propietary computing platform for executing parallel tasks on gpus. 

- as a developer you don't need to write kernels from scratch all the time.

- nvidia provides different primitive libraries for various purposes: cudnn (deep neural network) and cublas (linear algebra).

- there are also libraries like cute and cutlass, which help you write kernels at a higher level of abstraction while maintaining really strong performance.

- another source of kernels is flashinfer, is a library of high-perf. kernel implementations for inference.

- according to the book, most inference engineers will never need to write kernels. instead, kernel selection, like choosing a plugin from pre-existing kernels, is a key part of the optimization process.

- kernels are hardware specific. a kernel written for an h100 might fail to take advantage of the architecture and extra memory of a b200. in addition, porting handwritten kernels to run optimally on the new architecture might take substantial engineering work.

- if you followed my cuda series, we learned that launching kernels has some overhead, so it is usually better to combine them into a bigger one to reduce that cost. this is called kernel fusion (like in dragon ball... fusionnnn haaaaaa!)

- kernel fusion can be either an automatic or a manual process. compilers can identify straightforward fusion opportunities and automatically create fused kernels.

- but... more sophisticated algorithms like flash attention require a handwritten fused kernels. 

- and for those of us who would rather not debug cuda kernels... there are many deep learning frameworks and libraries that make our life easier.  

- pytorch has emerged as the clear leader at this level of the stack. though there is also tensorflow and jax.

    ![Deep Learning Frameworks](images/deep_learning_frameworks.png)

- pytorch lets you work with tensors in python and autograd takes care of calculating gradients for you... (convinient, right?).

- pytorch is useful for inference as well. `torch.compile` can speed things up by selecting kernels for your gpu and fusing operations together.

- safetensors saves model weights without executable python code. 

- onnx includes both the model weights and the execution graph, which describes how the operations connect.

    ![Model File Formats](images/model_file_formats.png)

- finally, you can run pytorch models with onnx runtime by exporting them to onnx, or with tensorrt by compiling them with torch-tensorrt. both runtimes are built for fast inference.

- onnx runtime is open source and works across different gpu types. tensorrt only supports nvidia gpus, but works particularly well for image and video workloads.

    ![From Pytorch to a Runtime](images/from_pytorch_to_a_runtime.png)

### Day 7

- picking up where i left off yesterday... here are the rest of my notes on chapter 4 of Inference Engineering:

- the book covers three main inference engines: vllm, sglang and tensorrt-llm. which one you pick depends on the model you're running, your hardware and the performance you need.

- vllm is a good place to start since it supports lots of models and hardware. there's also vllm omni for image, audio and video inputs and outputs.

- sglang is another option, especially for large MoE models like deepseek and kimi, which it has optimized implementations for. it also has sglang diffusion for image and video generation.

    ![Inference Engines](images/inference-engines.png)

- if you're using nvidia gpus, tensorrt-llm is another option. its kernels are tuned for nvidia hardware and it integrates really well with nvidia dynamo.

- hmm so what is this dynamo thing? nvidia first announced dynamo at gtc in march 2025. it's a distributed system for serving models across multiple machines. 

- dnyamo in a way feels like kubernetes for llm inference, coordinates gpus across multiple machines, routes request, etc.

- dynamo can use any of the three engines mentioned above as a backend: vllm, sglang or tensorrt-llm.

- if you're building an inference api for a foundation model you built from scratch, or serving an open model in a product with lots of traffic, dynamo might be a good option.

- according to the book, for smaller deployments is better to use the inference engines directly (vanilla vllm, ...). dynamo adds complexity and overhead.

    ![NVIDIA Dynamo](images/nvidia-dynamo.png)

- finally, the last section of chapter 4 focus on benchmarking and profiling.

- to put it in simple terms, benchmarking tells you how "well" your system is perfoming. while profiling tells you why is performing that way.

- benchmarking looks at the bigger picture, metrics like TTFT. profiling is more granular in nature, like how much time a softmax kernel takes to run.

- for benchmarking, you can use tools like sglang genai-bench, nvidia genai-perf, locust. also there are open-source eval datasets such as mmlu, gsm8k, swe-bench, and humaneval to get a realistic performance read.

- for profiling, tools like pytorch profiler, nvidia nsight systems (nsys), nvidia nsight compute (ncu), tensorflow, and tensorrt built-in profilers help you see where time and memory are actually going.

- the book also explained the importance of shadowing to get high-quality benchmark results.

- with shadowing, you send a copy of real production requests to your test system. that way you can benchmarking without affecting your original request.

    ![Benchmarking and Profiling](images/benchmarking-and-profiling.png)

### Day 8

- today i read chapter 5 of Inference Engineering. this chapter is extremely important, it introduces several optimizations: quantization, speculative decoding, caching, model parallelism and disaggregation. 

    ![Model Performance Techniques](images/model-performance-techniques.png)

- i'll work on one optimization a day so i can cover as much content as possible. so... let's start with quantization:

- quantization is the process of reducing numerical precision (less bits) of model weights and activations with the goal of lowering memory usage and improve inference speed. 

- quantization improves inference for both prefill and decode. prefill can run lower precision tensor cores with twice the flops. and decode only needs to load half as much data, doubling the memory bandwidth.

    ![Quantization](images/quantization.png)

- the book explains that working with quantized data have some overhead, so is not exactly twice as "good", it is usually 30% to 50% better performance for llms.

- one important concept to understand quantization is the "scale factor". you can think of it as a multiplier used during quantization to fit large or small numbers into a lower-precision format, such as fp8 or fp4.

    ![Number Formats](images/number-formats.png)

- for example, to store 12 in a format that whose max. value is 6, you can use a scale factor of 2. then keep that scale factor around so you can bring the value back later...

    ```text
    store:        12 / 2 = 6
    reconstruct:   6 × 2 = 12
    ```

- also important is the concept of dynamic range. which is basically how wide the number format's range is. a wider dynamic range means the format can handle both really tiny and really large numbers just fine!

- this is extremely important for quantization because a limited dynamic range can make precision errors more "noticeable".

- a popular tool for post-training quantization is nvidia tensorrt model optimizer (modelopt). its outputs work with all the major inference engines (vllm, sglang, tensorrt-llm).

- gguf is the most popular binary format on hugging face for sharing highly quantized models.

- the book also mentions mxfp8, mxfp4 and nvfp4, which help with dynamic range.

- the book recommends fp8 and mxfp8 as a nice balance between performance and quality. it also mentions fp4, especially nvfp4 as promising...

- for most inference work, you're not quantizing from scratch... you're usually quantizing a model that's already trained. the main choices are which parts to compress and which number format to use.

- finally, after quantizing, you want the quality loss to feel basically zero... so you compare the quantized model against the original.

- there are three twechniques for doing this check: perplexity score, intelligence benchmarks, or custom evals that match how you actually use the model.

    ![Quality Impact](images/quantization-measuring-quality-impact.png)

### Day 9

- still on chapter 5 of inference engineering... today we continue with the second optimization, speculative decoding:

- as we saw before, the decode phase generate tokens one at a time, and the main bottleneck is memory bandwidth.

- since decode is memory-bound, some gpu compute sits idle, so we can take advantage of that spare capacity to speculate :)

- the idea behind speculative decoding is to use a smaller, faster model to guess a few tokens ahead. then our target model (bigger model), validates those guesses. checking guesses is much cheaper than generating new ones, like checking a sudoku solution instead of solving it.

- so the small model we use to generate token guesses is called the "draft model", or with a bit more "affection", the speculator... :)

- ok... say our target model output so far is "the gpu". the draft model outputs guesses "[executes] [cuda] [kernels] [quickly]".

- now the target model, checks the guesses. since we already have all the draft tokens, it can check all four in one forward pass:

    ```text
    the gpu [executes]                      - accepted
    the gpu executes [cuda]                 - accepted
    the gpu executes cuda [kernels]         - accepted
    the gpu executes cuda kernels [quickly] - rejected
    ```

- now say the target model picks "efficiently" instead of "quickly". we keep the first three guesses and replace the last one: 

    ```text
    the gpu executes cuda kernels [efficiently]
    ```

- so we got four new tokens in one pass of the target model! we still have to pay the price of running the draft model, which is why for this to help the draft model needs to be fast!

    ![Speculative Decoding](images/speculative_decoding.png)

- speculative decoding usually improves tokens per second (TPS) and average inter-token latency (ITL). but no time to first token (TTFT).

- also the performance of speculative decoding depends on metrics such as: draft token cost, draft sequence length and token acceptance rate.

- the book explains that one of the most important decisions is which draft model to use. a good draft model has a high token acceptance rate and is not "expensive" to run.

- a few guidelines when picking a draft model: stay in the same model family, keep the draft model at least 10x smaller by param. count, and use fine-tuning or distillation to help it behave more like the target model.

- what we just talked about is "draft-target speculative decoding". the book also explains three other variants: medusa, eagle and n-gram.

- medusa: extra heads added to the target model itself, instead of one decoding head we have multiples. this method is not widely use in production.

- eagle: a draft model trained to take hidden states as input and generate speculative tokens as output. eagle is a really popular speculation method for general llm serving. it gets a high acceptance rate from a tiny model: less than 1b params.

- n-gram: instead of using any model at all, is basically a lookup table built from text the model has already seen. 

    
    ![Drafting Tokens](images/four-ways-to-draft-tokens.png)


### Day 10

- still on chapter 5 of inference engineering... today we continue with the third optimization, caching:

- so... prefill is the phase of llm inference where the model "processes" the input tokens and creates some useful "state" that gets used later in the decoding phase.

- for most inference engines, that useful "state" is the kv-cache. without a kv cache, every new token would force the model to recompute all the prior tokens, which would make inference painfully slow.

- every inference engine already uses kv-caching by default, but usually on a request-by-request basis. we can get even more "caching" by sharing that state between requests, instead of treating each input sequence in isolation...

    ![KV-Cache Reuse](images/kv-cache-reuse.png)

- the book talks about prefix caching, which is basically a way to skip prefill when requests start with the same tokens, by reusing an existing kv-cache from previous requests.

- as the name indicates prefix-caching works only from the start of the input sequence to the first non-repeated token.

- prefix caching really shines in the following cases: long system prompts, code completion, document retrieval, and multi-turn chats.

- so... to get the most out of prefix caching you need to put the static context first and dynamic context later.

- probably by now you must be wondering... hmm why not "substring caching"? i mean, let's be honest, prefixes only just makes everything harder, right? 

- the book mentions there is research like cacheblend, and lmcache is working on reusing non-prefix chunks too, but that needs extra corrections to stay accurate.

- so is clear that kv-caches are super valuable, but here is the bad news the eat a ton of memory... which is why inference engineers need to manage gpu vram carefully.

- part of the job is to tune how much memory the engine allocates to the kv cache. 

- once the cache fills up, old entries get evicted, which increases cache misses on later requests, ups...

- the book explains for getting more capacity, you can offload kv blocks to cpu ram, local ssds, or networked storage. g1 gpu memory is fastest but small, while g2, g3, and g4 storage offer bigger capacity with lower bandwidth.

- basically... the further you move away from the gpu chip, the slower your memory bandwidth becomes, but your storage capacity gets bigger. tradeoffs, tradeoffs... 

- in production, it helps to send requests from the same user or with the same context to the same replica when possible, so it can reuse what's already cached. replicas can also share cached sequences through a global kv cache over the network.

    ![Cache Aware Routing](images/cache-aware-routing.png)

- finally, long context has a cost too... once you're dealing with 32k, 64k, or 128k tokens, the kv cache can eat up a lot of memory and slow down inference.

- for this flash attention, paged attention and chunked prefill help to make those longer contexts more manageable.

    ![Long Context](images/kv-cache-long-context.png)

### Day 11

- still on chapter 5 of inference engineering... today we continue with the fourth optimization, model parallelism:

- frontier llms today are usually too big for a single gpu... just to give you a sense, check out the image below for the memory breakdown of deepseek-v3 with 671b params (fp8).

    ![How Many GPUs?](images/how-many-gpus.png)

- that's a big problem because the kv-cache is also quite demanding on memory. for example, once you host the weights, the kv-cache often eats 80% or more of the remaining vram.

- so by now it should be clear that we can't just run our models on one gpu and call it a day... multiple gpus are needed.

- but here's the deal... once we're on more than one gpu, we have to worry about how they talk to each other! 

- in chapter 3 we saw that gpus use nvlink and nvswitch inside a node, and infiniband between nodes. those interconnects are "fast", but they're still much slower than the memory bandwidth inside a gpu.

- because of this, we need to design parallelism carefully around the hardware layout...

- hmm so how do we actually split the model across gpus? the book covers three main options: pipeline parallelism (pp), tensor parallelism (tp), and expert parallelism (ep).

- with pipeline parallelism, we split the layers across gpus. it sounds straightforward, but latency is often poor and the gpus spend too much time waiting around... so it's usually not our first choice.

- tensor parallelism splits the tensors inside each layer across gpus. this works really well when we want low latency and all our gpus are in the same node.

- finally, we have expert parallelism for moe models... here we spread whole experts across gpus, which can help us get more throughput. the gpus also need to talk less than with tensor parallelism, especially since we can keep a copy of the router on each gpu.

- so... if we want low latency on a single node, tensor parallelism is usually our best bet. expert parallelism helps us get more throughput from moe llms, and pipeline parallelism is pretty much only used when we need multiple nodes.

    ![Model Parallelism](images/model-parallelism.png)

    ![Parallelism As Matrices](images/parallelism-as-matrices.png)

### Day 12

- still on chapter 5 of inference engineering... today we continue with the last optimization from this chapter, disaggregation:

- disaggregation, in the context of inference engineering, means separating prefill and decode on separate gpus.

- when prefill and decode run on the same node under heavy traffic, they can interfere with each other. this could happen with large batches or if the node is using optimizations that take a lot of compute.

- in those cases, disaggregation can reduce that interference by moving prefill and decode apart, as long as there are no "crazy" interconnect bottlenecks, for example nvlink or infiband memory bandwidth limits, etc...

- anyway... the book introduces three types of disaggregation:

- "basic" disaggregation: prefill and decode run on separate nodes. in this type, the prefill engine sends the kv-cache to the decode engine over the hardware interconnect. i called it "basic" to help with the explanation, because the book just calls it "disaggregation," which is a bit unclear imho...

    ![Basic Disaggregation](images/basic-disaggregation.png)

- conditional disaggregation: decode first checks if the request can be handled locally, in the decode engine. otherwise, it sends the request to the prefill engine. this is useful because real traffic is "mixed", not every request needs full disaggregation...

    ![Conditional Disaggregation](images/conditional-disaggregation.png)

- dynamic disaggregation: the number of prefill and decode engines can change at runtime to match traffic. nvidia dynamo provides configurable thresholds to make this type of disaggregation possible.

    ![Dynamic Disaggregation](images/dynamic-disaggregation.png)

- finally, it is important to know when disaggregation makes sense... the book shares three guidelines:

- you're serving a lot of traffic, roughly 100m to 1b tokens per day depending on model size.

- you're serving a large model, at least 100b parameters.

- your traffic is prefill-heavy with long inputs.

- if the first two aren't true, you're probably paying for extra hardware for small gains.

- if the third isn't true, the extra gpus might be better used for more replicas, since decode engines are more efficient for short sequences or prefix cache hits.

    ![When To Disaggregate](images/when-to-disaggregate.png)

### Day 13

- today i started reading chapter 6 of inference engineering. this chapter is about model modalities. i'll cover one subsection per day. we're starting with vision language models.

- the book put it super simply... a model modality describes what types of input it accepts and what types of output it creates.

    ![Model Modalities](images/model-modalities.png)

- vision language models, or vlms, take one or more images or videos along with a text prompt and generate a text response.

- usually the language model part is much larger than the vision encoder... the book show a mistral large example where the language model part is 270x bigger than the vision encoder... note this does not make the vision part less important during inference.

- the book explains that images turn into a lot of visual tokens, and those bigger inputs make the kv-cache bigger.

- as a way to gain some "intuition" about this, a high-resolution image turns into ~1000 tokens. 

- which is why all the optimization techniques from chapter 5 come in handy when hosting vlms. on top of that, vlms can also use downsampling to reduce token usage, especially for multiple images or video inputs.

    ![Vision Language Model](images/vision-language-model.png)

- the book explains that a "video is not the sum of it's frames"... 

- there is audio, and super important the way frames transition between each other communicates "motion", which is lost when you snapshot a single frame...

- and should not be too difficult to imagine, since there are many frames in a video a raw video can create a huge token count! 

- so downsampling frames and resolution is basically "must-have" to fit a clip into one request.

    ![Video in VLM](images/video-in-vlm.png)

- finally, the chapter introduces omni models, which are type of model that can take multiple input types and produce multiple output types.

- omni-models can "blend" multiple modalities, magic... :)

- unfortunately, practically speaking, smaller and more specialized models tend to be faster and more accurate.

- which is why in the "wild" (the real world) it's more common to see specialized pipelines, like pdf parsing, image ocr, audio transcription, etc, instead of one mighty omni-model!

    ![Omni-Models](images/omni-models.png)


### Day 14

- today we continue with chapter 6 of inference engineering. section 6.2: embedding models.

- in simple terms, an embedding model converts a "modality" into a vector representation. here "modality" can be image, text, audio, video, etc.

- a vector is just an array of numbers, like [1, 2, 3, 4].

- vectors are an extremely powerful representation, once you transform your data into a vector space you can use "relatively" simple math to do search, recommendations system, etc. 

- embedding model inference workloads usually comes in two "flavors": low latency lookups or high-throughput backfills.

- low latency lookups are usually user-facing queries that need to be "fast" (low latency).

- high-throughput backfills is batch processing of documents, this is usually async, and tend to be "long" running tasks.

    ![Embedding Models](images/embedding-models.png)


- most embedding models on hugging face fall into two transformer families: bert-based or llm-based.

- bert-based are encoder only neural networks, usually with <1B params.

- llm-based are modern language models, usually <= 8B params.

- llm-based models tend to be more "capable"... while bert-based models are usually faster (lower latency).

- there are also models which support matryoshka representation.

- those models are trained in a way that lets you shorten their vectors dimensions...

- for example, you could take a 768 number vector and keep only the first 128 numbers.

- the shorter vector can still be used for search, which saves storage and makes comparisons faster.

- the tradeoff is that you may lose some accuracy, but it's a reasonable price to pay for less storage space...

    ![Embedding model choices](images/embedding-model-choices.png)

- text embedding models can run on multiple runtimes: vllm, sglang, infinity or hugging face tei.

- for best performance, the book recommends tensorrt-llm.

- llm-based embedding models benefit from fp8 quantization.

- to test the quantization: we can embed the same inputs with both models (before quan. and after quan.) and compare the vectors using cosine similarity, the goal is to get at least 99% similarity.

- finally, in high-traffic embedding deployments, batching and queueing matter a ton! 

- because these embedding models tend to handle much bigger batches than other models.

- also... a single request can group dozens or hundreds of text inputs together.

- and many requests can run in parallel on one gpu, since even demanding embedding models are still small and fast.

    ![Serving Embedding Models](images/serving-embedding-models.png)

### Day 15

- today we continue with chapter 6 of inference engineering. section 6.3: asr models.

- asr stands for automatic speech recognition.

- asr models take audio as input and output text.

- the most popular asr model to date is openai whisper.

- whisper comes in many sizes... tiny, base, small, medium, large and "turbo", ok... "turbo"

- whisper large and turbo are usually good enough for most latency requirements.

- whisper is an encoder-decoder model. 

- the encoder turns an audio waveform into a feature representation, using a log-mel spectrogram. 

- the decoder takes those audio features and outputs tokens.

- hmm, what is that log-mel spectrogram thing? it's an audio spectrogram, ok... so what's a spectrogram? 

- so a histogram tells us which frequencies are present... 

- while a spectrogram tells us "when" those frequencies happen and "how strong" they are.

- the book recommends tensorrt-llm since it helps a lot on the decoder side with batching, it has a fast c++ runtime, and nicely optimized cuda kernels.

    ![Whisper](images/whisper.png)

- realtime transcription is also another important use case, for example voice agents. 

- for realtime we should aim for a 200 ms round trip per audio chunk, this is no arbitrary number, it is the average human reaction time. 

- the book explains some of the big wins when optimizing whisper come from the infrastructure orchestration, not just model optimizations.

- for asr streaming is a must-have, this is usually done at the api layer using a websocket connection. 

- streaming transcription uses a voice activity detection (vad) model to watch the incoming stream and cut it into chunks for the asr model.

- vad is extremely important, without it the asr model wastes resources processing "silence"... basically audio chunks with no speech.

    ![Whisper Realtime](images/whisper-realtime.png)

- one limitation of the whisper model is that it can only support 30-second chunks, so to handle long files we need a separate pipeline.

- to measure performance of long file transcription there is a metric: real-time factor (rtf), hmm not the best name...

- so for example, if a typist can transcribe a whole text in 30 mins, that is an rtf of 2x, or if a machine does it in less than 4 seconds, that is an rtf of 1000x.

- the book explains that for fast transcription of long files we need a multiple step pipeline, see the image below. 

    ![Whisper Long File Transcribe](images/whisper-transcribe-longfiles.png)

- finally, the chapter introduces diarization... man that word is so hard to pronounce... 

- in simple words "diarization" is figuring out "who is speaking" and "when" in an audio recording.

- diarization models are a different "beast". instead of transformers, diarization uses a pipeline of old school ml models for segmentation, embedding and clustering.

- even with optimizations diarization usually takes at least twice as long as transcription.

    ![Diarization](images/diarization.png)

### Day 16

- today we continue with chapter 6 of inference engineering. section 6.4: tts models.

- tts models takes text as an input and produce audio as an output, specifically speech.

- the book mentions that starting in 2025, open models like orpheus tts started generating speech that sounds surprisingly human.

- modern tts models are basically fine-tuned llms. for example, orpheus is derived from llama 3.2 3b. that's why many llm optimizations work for tts models too.

    ![TTS Models](images/tts-models.png)

- hmmmm so you may be wondering how we can turn an llm into a tts model? a few things need to happen...

- first, we "teach" the llm an audio vocabulary with tens of thousands of audio tokens... basically giving it a way to represent sound.

- then, we train it on pairs of text inputs and audio tokens as outputs.

- lastly, we add an audio decoder to turn those audio tokens into speech we can actually listen to.

- there are different metrics to measure the performance of a tts model: time to first byte (ttfb), time to first sentence and tokens per second (tps).

- note for tts model we don't need "infinity" tps, around 80 to 100 tps is often enough for real-time audio.

- past that point, it is better to use the extra compute to scale throughput, like supporting more concurrent users.

- just like with asr models, the performance gains for real-time tts systems usually come from infrastructure.

- like asr, the biggest speedup comes from streaming over websockets instead of sending a big text and waiting for huge audio chunks.

- important as well, tts models don't do great with long inputs... speech can start to degrade after about 30 seconds.

    ![Realtime TTS](images/tts-realtime.png)

- finally, the books introduce speech-to-speech models a new cool area of research.

- these models, instead of a cascade of models working together, let a single model handle the whole pipeline, basically from audio to audio, without text conversion in the middle, pretty cool! 

- according to the book, at the moment there are not commercially viable open speech-to-speech models.

- and so far, closed options like gpt-realtime are less capable and more expensive than multi-model pipelines.
    
    ![Speech-to-Speech Models](images/tts-research.png)

### Day 17

- today we continue with chapter 6 of inference engineering. section 6.5: image generation models.

- an image generation model can accept either text or a reference image to produce a new image.

- image generation models are usually iterative denoisers, not autoregressive token generators (like llms).

- image models tend to be much smaller than frontier llms, inference for those models is typically constrained by compute, not by bandwidth. 

- the reason is because image models kind of "reuse" the same weights to perform lots of calculations (compute) across image features. 

    ![Image Models vs LLMs](images/image-models-vs-llms.png)

- good to keep in mind, image generation model cards usually show really basic inference examples using the `diffusers` lib.:

    ```python
    pipe = DiffusionPipeline.from_pretrained("model-name")
    image = pipe("A cat").images[0]
    ```

- those examples are focused in simplicity rather than performance, so chances are there is plenty of room for optimization... 

- in case you don't know, a model card is documentation for an ai model. it explains what the model does, how to use it, its limitations, and usually includes a few code examples.

- so... if you're doing high-performance image model inference, use one of these libraries: sglang diffusion, tensorrt or pytorch.

- also, you can further optimize by using more efficient kernels: attention (flash attention 2, 3, 4), norm. functions like rsnorm, gemm, etc.

- the book explains that torch compilation is also really important. 

- it can automatically fuse multiple operations into a single kernel, fusssiiioonnn haaa!

- you can also plug in your own optimized kernels when needed.

    ![Faster Image Model Kernels](images/faster-image-model-kernels.png)

- also you can compile for the exact gpu you're targeting, for example: if you want to run on a b200, compile on b200.

- finally, the book explains image generation is a step by step process. early steps create the basic outline, while later steps fill in the details.

- normally, each step runs the denoising model twice: once with prompt guidance and once without.

- there's a cool trick... you can turn off prompt guidance in later steps, saving a lot of compute without sacrificing much quality.

    ![Faster Image Generation Trick](images/faster-image-gen-trick.png)

### Day 18

- today we continue with chapter 6 of inference engineering. section 6.6: video generation models.

- for all modalities we have seen so far, video generation is the most demanding. 

- the book suggests throwing your best gpus at it... like blackwell or rubin.

- more recent gpu architectures can help with memory for context parallelism, faster attention and better quantization formats.

- just to put things in perspective, there are two common approaches when it comes to video generation: each frame generated separately (a.k.a. framewise, the old way), or all frames generated together (the current modern approach, the latent way...).

- why is like that? early on, video models basically generated each frame on its own... so things could shift from one frame to the next. 

- these days, modern diffusion models usually denoise the whole video together in latent space, keeping track of what's in each frame and how it changes over time.

- probably not a surprise, but video generation is a lot like image generation, except it renders a whole video in latent space.

- on day 4 of this series, we saw that latent space, as a reminder, is just a compressed representation of data... in this case, video data.

- one thing to keep in mind: for video generation, batching doesn't help much... the models are too compute hungry!

- so a common setup that usually works well is running one video at a time on a full node of eight gpus, going brrrr...

- so if you want to generate more videos (better throughput) for less money, you need to make the video model itself faster.

    ![Video Models](images/video-models.png)

- the book explains that attention is about 70% to 80% of the compute for video models. as you can imagine, it's important to optimize...

- some of the optimizations highlighted by the book were: "better" kernel selection (flash attention, deepgemm, cute, etc), timestep caching, transformer caching, attention quantization (fp8), blockwise quantization (mxfp8), selective step quantization, selective layer quantization, and sageattention.

    ![Faster Video Attention](images/faster-video-attention.png)

- finally, video models usually use context parallelism instead of tensor parallelism.

- with context parallelism, each gpu gets a copy of the model weights... this can be done in b200. the gpus then split the attention work using something like ring attention...

    ![Context Parallelism](images/context-parallelism-for-video.png)

### Day 19

- today we're starting chapter 7 of inference engineering, the final chapter of the book. this one focuses on running inference in production. as usual, we'll work through one section per day, so let's begin with section 7.1: containerization.

- containers turn a program into a packaged artifact that can run "anywhere".

    ![Containers](images/containers.png)

- this helps with the typical excuse: "it works on my machine".

- containers tend to be lightweight because they share the host operating system kernel. here "kernel" means linux kernel, not cuda kernel. 

- containers are also different from virtual machines, which usually ship with a full-fledged operating system.

- as the book puts it, containerization these days is basically synonymous with docker. the blue whale... not to be confused with deepseek, which is another blue whale...

- docker hub is a popular image registry for ai, kind of like hugging face for weights or pypi for python packages.

- inference software in general comes with a lot of dependencies... and getting them all to work together can be a pain. once you have a working setup, containers help you keep it that way.

    ![Dependencies](images/containers-deps.png)

- that means pinning versions for cuda, cudnn, drivers, python packages, the inference engine, and system packages. all that while trying to keep the container image small...

- finally, for deployment "convenience" there are nvidia inference microservices (nims), which are pre-built optimized docker containers for popular open models.

- nims come in two types: multi-llm and llm-specific.

- with a multi-llm nim, you can run different models from the same family on supported gpus.

- an llm-specific nim is tuned for a particular combination of model, gpu, and performance settings.

    ![NVIDIA NIMs](images/containers-nims.png)

### Day 20

- today we continue with chapter 7 of inference engineering: section 7.2, autoscaling. 

- this is a really long section, so i'll split it into two parts to make sure we cover the content properly, here is part 1:

- as the book puts it, the goal of autoscaling is to make sure you always have enough resources to serve incoming requests, keep latency within your service level agreements (slas) and not waste money on idle gpus.

- simple enough, right? not really...

- since this is a hard task, kubernetes to the rescue... it acts like a manager for your model containers, making sure replicas are created and run on machines with the right resources (gpu, memory, etc).

- kubernetes splits the work into two components: the control plane and the worker plane. the control plane handles routing and scaling decisions. the worker plane runs the containers.

- so to be a bit concrete autoscaling is dynamically adjusting how many replicas of a model are running at a given time, the idea is that capacity should match real demand.

- when deciding when to autoscale, there are two main indicators to watch: utilization and traffic.

    ![Autoscaling](images/autoscaling.png)

- utilization looks at gpu memory or compute usage to decide when to scale. the problem is that this can be a lagging indicator. gpu compute usage may only rise once requests start running, and by then more requests may already be waiting in the queue.

- traffic watches how many requests are coming in. it can pick up a spike in demand and start scaling before that spike shows up in gpu usage.

- utilization and traffic can disagree, for example, a few requests with very long contexts can push gpu utilization to 95%, even when traffic is really low... that's why it's best to monitor both together.

- there are many knobs to tune for autoscaling, some key ones are: min replicas, max replicas, autoscaling window, scale down delay, and concurrency target.

- most of these are self-explanatory, but the autoscaling window needs a bit more explanation. it's how far back you look at recent traffic to decide whether to scale up or down.

- to scale based on traffic, you need to know how many requests each instance can handle at once.  

- most model inference services use batching to process multiple requests together. 

- there are several approaches for batching: static, dynamic, and continuous batching.

- static batching waits until the batch is full to start. 

- dynamic batching starts when the batch fills up or a timeout is reached, whichever comes first. 

- continuous batching adds new requests as others finish and free up space.

- when it comes to batching, there's a tradeoff between latency and throughput: bigger batches tend to increase throughput, but usually at the cost of higher per-request latency. no free lunch!

    ![Batching](images/batching.png)

- finally, cold start is the time it takes to spin up a new replica of a model. 

- ultimately, cold start speed boils down to the following questions... how fast can you get gpus into the cluster?. how fast can you load the container image? how fast can you load the model weights? and how fast can you start your inference engine, including any compilation.

    ![Cold Start](images/cold-starts.png)


### Day 21

- today we continue with chapter 7 of inference engineering: section 7.2, autoscaling, part 2:

- once you have multiple replicas running in kubernetes, the system has to decide which one gets each request.

- there are usually two ways of doing this: you can either use a load balancer or a router.

- but what is the difference? they are both sending the requests to a replica, right?

- the difference is actually in how the decision is made. load balancers tend to be a bit dumber... they distribute incoming traffic based on strategies like round robin, least connections, etc.

- a router makes request-aware decisions to select the best replica, so a router could consider kv-cache locality or current gpu load. so it answers the question "which replica is best for this request?" the load balancer, on the other hand, answers the question "how should we distribute this request across the available replicas?"

- the book also explains different types of routing such as: kv-cache aware routing and lora-aware routing. 

- kv cache-aware routing can send a request to a replica that already has a matching prefix.

- lora-aware routing can send it to a replica that already has the right lora fine-tuned weights.

- by now it should be clear that any good router needs to use information about the request and the infrastructure state to decide on the best path for the request, for example: sequence length, prefix, lora needs, etc...

    ![Routing Requests](images/routing-request-to-replicas.png)

- when traffic spikes... the system also needs to "hold" requests while resources catch up. otherwise, requests will be dropped, which is probably not a good thing... :)

- a queue helps handle this sort of issue. basic queues are first-in, first-out, but if you have more complex needs, you can use a priority queue. for example, during heavy traffic, you could give enterprise users priority over consumer users.

- advanced autoscaling systems can "scale to zero", meaning no replicas stay active when there's no traffic... when requests come in again, the system automatically scales back up.

- for scale to zero to work, the system needs fast cold starts and reliable queueing. this makes sense, you want the system to come online as fast as possible without losing requests...

- scale to zero is great for development, where you can afford some extra latency on the first request. it also works well for periodic agentic workloads that only run during certain business hours.

- finally, many ai applications these days need to use multi-model and multi-stage pipelines.

- because of that, different stages can have different hardware and scaling needs.

- for example, a voice activity detector (vad) can run on a smaller gpu than a transcription model or an llm.

- so as an inference engineer, it's your job to figure out which parts need to scale independently. that way, each part gets the right type and amount of resources.

    ![Component Scaling](images/component-scaling.png)

### Day 22

- today we continue with chapter 7 of inference engineering: section 7.3, multi-cloud capacity management.

- yesterday, we saw how autoscaling helps inside a cluster of gpus.

- now things get even more "fun" when we are dealing with global workloads. this means gpus spread all around the world!

- why bother? one cluster is complicated enough, right? well, there are several benefits: more capacity, better redundancy, lower latency (servers close to users), and easier compliance (regulatory requirements, etc.).

    ![Multi-Cloud Inference](images/multi-cloud-inference.png)

- getting access to gpus (procurement) is not a trivial task these days... hyperscalers (aws, gcp), neoclouds (coreweave, nebius), and resellers (sf compute company) each have their own nuances.

- securing gpu capacity for newer hardware is especially hard... providers often reserve gpus for their biggest customers on long-term contracts.

- when buying gpus you have usually three options: reserved, on-demand, and spot instances.

- reserved means booking hundreds or thousands of gpus for months or years at a discount...

- on-demand lets you rent individual instances as needed, within your quota, at a higher hourly rate. 

- spot is cheaper, but the provider can take instances back with just minutes of notice.

- for large inference workloads, the common approach is to rely on cheaper reserved gpus and add on-demand or spot instances when traffic spikes...

- if you're running a worldwide app, chances are you're going to need a global load balancer.

- one thing to avoid is sending traffic across time zones, for example, sending singapore traffic to san francisco...

- as a rule of thumb, crossing a time zone adds about five milliseconds of latency, so keep those workloads near your users...

    ![Getting GPUs](images/getting-gpus.png)

- some bad news... according to the book, gpus fail more often than you would expect :(

- in the llama 3 paper, researchers ran 16,000 gpus for 54 days and saw 419 unexpected interruptions... about one failure per 50,000 gpu-hours.

- it does not sound so bad, right? well... one 8-gpu node running for a year is over 70,000 gpu-hours, so it will happen. expect it to be on a friday :)

- finally, it is extremely important that inference is secure and compliant, this includes: user data, model weights and infrastructure. 

- if you don't need to store user inputs or model outputs, not storing them is one of the easiest ways to reduce risk, remember no one can't stole the data you don't have ;)

- multi-cloud deployments often help with compliance as a side effect of picking the "right" provider. those providers must have certifications such as soc 2 type ii or hipaa.

- in addition to that, multi-cloud deployments need to satisfy data residency rules in some cases, like keeping canadian data in canada and american data in the united states.


    ![World Wide Inference](images/worldwide-inference.png)

### Day 23

- today we continue with chapter 7 of inference engineering: section 7.4, testing and deployment.

- before going "live", it really makes sense to test your inference engine end-to-end. this is not just about getting a checkmark that says "pass", it's about making sure the whole system actually works.

- there are several testing strategies for inference: manual testing, load testing and shadow traffic. 

- manual testing is basically hacking a script to generate synthetic traffic for the inference service.

- load testing as the name suggests, sends a lot of traffic to see if the system can handle it... while staying somehow "functional".

- shadow traffic is just cloning live traffic... the idea here is to mimic real conditions as closely as possible.

    ![Testing](images/testing-before-you-deploy.png)

- when it is time to deploy, high-availability deployments are really important for avoiding downtime.

- the book explains two common ways to do this: blue-green deployment and canary deployment.

- with blue-green deployment, you spin up a full copy running the new version, then switch all traffic over at once. the old version stays ready in case something goes wrong and you need to roll back...

- canary deployment starts small... send a few users to the new version and see how it behaves. if everything looks good, gradually send more traffic its way...

    ![Zero-Downtime Deployment](images/zero-downtime-deployment.png)

- once you move from a public api to running inference on your own gpus, figuring out costs gets a bit trickier... you can't just count tokens and multiply by a price anymore :(

- with dedicated inference, you have more control over what each request costs, but there's more to keep track of... for example: batch sizing, traffic patterns, and input/output sequence lengths, etc...

- with a public api, the math is pretty simple:

    ```text
    price per million tokens x usage in millions of tokens.
    ```

- for example, $2 per million tokens × 3 million tokens used = $6... then account for things like cache hits or volume discounts, then you have it!

    ![Estimating Cost](images/estimating-cost.png)

- finally, since inference services for the most part are "mission-critical" you need to keep an eye on how they're running!

- what does that mean? monitoring...

- ok... what to monitor? as much as you can: total request volume, request, response size, response codes, latency (p50, p90, p99), replica count, utilization, queue depth, etc...

    ![Observability](images/observability.png)

### Day 24

- today i finished chapter 7 of inference engineering: section 7.5, client code, the last chapter of the book.... 

- great learnings so far! tomorrow we continue with the next "quest", stay around! :)

- a lot of "tech" is going into making inference engineering work... cuda, kubernetes, vLLM, etc. but one thing is often overlooked is client code.

- what do we mean by "client code"? well, for inference to happen, your computer has to be able to reach the server where the model is hosted, so a request has to go from your machine to that server.

- there's nothing magical about this. it's a typical client-server model: your machine is the client, and the inference service is the server.

    ![Client Code](images/client-code.png)

- the openai sdk is a popular choice for sending requests to a inference service. you can also use libraries like langchain, vercel ai sdk, litellm or llamaindex.

- the book explains that setting up an https connection requires a tls handshake, which adds significant latency... the way to go here is to reuse the session and avoid repeating the tls handshake for each request. 

- the openai sdk handles this under the hood, but if you're building your own custom http client make sure you're not doing repeated tls handshakes...

    ![Client Latency Overhead](images/client-latency-overhead.png)

- keep in mind, "http" is not always the way to go... for real-time apps you might want to keep a connection open so the client and server can keep exchanging messages... websockets are nice option for this.

- if you're processing lots of documents and don't need results right away, async jobs make a lot of sense... this usually means your workload is optimize for throughput, whenever you identify this pattern think async...

- an async request is a "fire and forget" kind of thing... the way this is usually implemented is a follow: the client sends a request, the server acknowledges the job, then sends the results back via a webhook when they're ready.

    ![Async Inference](images/async-inference.png)

- finally, streaming is a nice way to make your app feel "responsive"...

- for text output, http usually works pretty well... unless you have really "special" requirements.

- for other modalities like video and audio, it's better to reach for something more "fancy" like websockets or grpc :)

- websockets and grpc create a bidirectional connection between the client and server, where both sides can send messages as long as the connection stays open.

- pick websockets when you're sending unstructured and real-time data, like audio.

- pick grpc when you’re dealing with structured data: requests sent via grpc must follow a predefined schema. that schema thing is not "free", it involves parsing... so it adds some overhead to the comunication. 

    ![Streaming Protocols](images/streaming-protocols.png)


### Day 25

- yesterday we finished the book inference engineering by philip kiely. this was an amazing introduction to this new field... i still have a lot to explore, but now i have a much better idea of where i'm going.

- just to put it in perspective, reading that book in a way felt a bit like finding the map in a zelda dungeon... so you enter the "spirit template" completely clueless of what is going on in there. you open that chest which contains the dungeon map... suddenly you can see how the rooms connect and where to head next. you still have to beat the final boss, but at least you have a way forward!

- so... what's next? i would like something more hands-on. i recently bought a book by elliot arledge: [cuda for llms](https://www.manning.com/books/cuda-for-llms).

- the book content matches really well with my initial plan of going to the cuda side of inference engineering, so for the next few days i will cover this book.

- we're starting with chapter 1 of cuda for llms. the chapter title is: "when pytorch just isn't enough"

- this is a bit long to cover in one post, so expect two or more...

- using the gpu hardware effectively is critical for both training and inference, especially when doing llm inference.

- writing cuda is in a way the most direct way to control what the gpu is executing. 

- pytorch uses cuda under the hood to run (and other backends). if you've used pytorch before, the following line probably looks familiar:

    ```text
        model = model.to("cuda")
    ```

- this is telling the program to transfer the model and its parameters to the gpu memory.

- so if cuda is so cool... why aren't we all writing it? when exactly do we need those custom kernels?

- the book explains that there are several "scenarios" where it makes sense to write cuda from scratch, for others you are probably better off picking something like cubBLAS, cuDNN, etc. for example:

- a framework contributor implementing a kernel for a new architecture.

- a kernel engineer at a large ai lab (xai, anthropic, etc) optimizing inference throughput.

- an edge deployment engineer for a low latency robotics use case.

- an algorithms researcher developing new performance optimizations, like flash attention.

    ![When you do need custom CUDA?](images/when-do-you-need-custom-cuda.png)

- finally, pytorch ships with a bunch of prewritten gpu kernels, sometimes those kernels are not as "optimal" as they could be, there are several reasons for that.

- the first is that the default kernels play it safe, they need to ensure the kernel works for all users, even if that makes them a bit slower.

- also, new gpus add features that libraries take a while to support... so a custom kernel can use them and beat the default.

- pytorch is still the right tool for most use cases. it just helps to know when its prewritten kernels are not fast enough and writing your own might be better...

    ![Why write your own kernels](images/why-write-your-own-kernels.png)

### Day 26

- today we continue with chapter 1 of cuda for llms: "when pytorch just isn't enough".

- in cuda programs you're always working in two different contexts: the host, your cpu and the device, the gpu.

- the cpu manages the ram, and the gpu manages vram. vram stands for video ram, and it's an historical thing. remember, gpus were not initially created for ai, but for 3d graphics.

- cpu and gpu architecture are quite different, cpu has a few complex cores with big caches, gpu has "many" small cores running the same instruction on different data at once. also, gpus put way more into the arithmetic logic units (the cores) and way less into cache and control flow.

    ![CPU vs GPU](images/cpu-vs-gpu.png)

- what is a kernel? as the book explains, this is a really crowded term: popcorn kernel, linux kernel, military colonel, or convolution kernel? none of those :)

- in really simple terms, a kernel is a function that runs on the gpu. each thread in a kernel gets a piece of the "action", in other words, a small piece of the data. from the developer's perspective, you write your kernel as if you're working with a single thread.

- a typical cuda program looks something like this: allocate gpu memory, copy input data to the gpu (device), run your kernel(s) on the gpu, and copy the results back to the cpu (host).

    ![CUDA kernels](images/cuda-kernels.png)

- finally, as the book put it, every time you see the same operation applied to a bunch of different data, your spider sense should activate: "parallelize opportunity".

- computer scientist, yep you and i... call this pattern simd. it sounds a bit like "cindy". this means single instruction, multiple data. if you want to learn more check out the flynn's taxonomy.

- here is the thing... gpus do not use exactly "simd", but a close cousin :) "simt"... the book explains that this distinction is super important. in "vanilla simd", every lane executes the same instruction in a lockstep, and it is not possible to diverge. for simt, individual threads can branch independently.

    ![SIMD vs SIMT](images/simd-vs-simt.png)

### Day 27

- today i finished chapter 1 of cuda for llms: "when pytorch just isn't enough".

- modern gpus have a complex memory hierarchy. you might have seen the memory hierarchy pyramid, with the top being the registers (fastest) and the bottom being cpu ram (slowest). 

- in principle it's really simple... the closer you are to the chip, the faster you go. is a speed of light thing, you can't mess up with physics! 

- for a h100 these are the latency numbers in cycles: register ~1 cyle, shared memory / l1 ~30-40 cycles, l2 cache ~250 cycles, vram ~500 cyles. 

- put it this way... if reading a register takes around 1 sec, you would wait over 8 minutes for fetching something in vram!

- so should be clear by now, if you want to run fast you need to stay in the fastest possible memory tier for as long as possible.

    ![GPU Memory Hierarchy](images/gpu-memory-hierarchy.png)

- so for example: if you're doing a matrix multiplication, or "matmul" with a little extra love... a naive implementation reads the matrix entries from global memory, while an optimized one uses shared memory instead.

- the book explains how optimizations form a "ladder" that builds on itself as you move along the levels, and how most developers probably won't go beyond pytorch built-in functions.

    ![The Optimization Ladder](images/optimization-ladder.png)

- we can all agree gpus are awesome, but we have to be careful in not becoming the man with a hammer, that thinks everything is a nail... gpu are not suitable for all tasks, in fact there are some tasks when you're better off staying in cpu. 

- the book gave a few examples where the gpu is not so "great": 

- tiny dataset problems, where moving data from cpu to gpu tends to dominate the runtime. 

- low arithmetic intensity, where you're limited by memory bandwidth.

- irregular workloads, a lot operations with unpredictable branching. parallelism just breaks apart.

    ![When a GPU does not help](images/when-a-gpu-doesnt-help.png)

- finally, the book explains deep learning is pretty much a lot of matrix operations, which is exactly the environment where a gpu shines!

- some of the most common operations are: matrix multiplication (gemm), element-wise operations (relu, gelu, and so on...), convolutions, gradient computations, attention mechanisms, etc.

    ![The Math inside Deep Learning](images/the-math-inside-deep-learning.png)


### Day 28

- today i started chapter 2 of cuda for llms: "your first cuda program".

- if you followed my 100-day cuda series, we have covered similar content already. still... it's good to revisit the basics through different lenses.

- remember "true experts continually deepen their mastery of the basics" -- edward b. burger, the 5 elements of effective thinking

- it's important to have a clear understanding of what a gpu and a cpu are good for. 

- you can think of a cpu as a formula 1 car. it takes you from point a to point b really fast. cpus are optimized for latency.

- a gpu on the other hand is like a cargo ship, it takes more time to start, but once you load the containers you can take a lot of "stuff", gpus are optimized for throughput. 

    ![Latency vs Throughput](images/latency-vs-throughput.png)

- the book explains that when it comes to deep learning, throughput is all that matters... we don't care about doing one single multiplication really fast. we care about doing billions of them!

- the chapter explains a simple example of vector addition (vecadd). this is like the "hello world" of cuda... 

- that example in particular is not super important, but what is useful is understanding the basic anatomy of a cuda program. see the image below.

    ![Anatomy of a CUDA program](images/anatomy-cuda-program.png)

- finally, sometimes it helps to see the cpu and gpu versions of a program side by side to understand the differences...

- if we compare the cpu and gpu versions of vecadd, we can see that the outer loop in the cpu code is replaced by an expression that looks like this for the gpu code:

    ```
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    ```

- if you are learning cuda, that is probably one of the most important lines ever, and it appears everywhere... 

- as we mentioned before, when you launch a gpu kernel, you launch a bunch of threads running the same code... 

- each thread gets the same kernel code, but the indices it receives are different...

- you can use those indices to decide which part of the array to work on... clever, right?

- for vecadd, the trick is to launch enough threads to cover the complete array. each thread adds one pair of elements and writes the result at its own index, which is why the lengths of arrays a, b, and c (the result) are exactly the same.

- so... on the cpu, the loop processes the array one pair at a time (assuming a single thread, the default for lazy developers, including myself here...).

- that's the idea... with the gpu, each thread takes a small piece of the work... with the cpu a single thread works a ton!

    ![Vector Addition CPU vs GPU](images/vecadd-cpu-vs-gpu.png)

### Day 29

- today i finished chapter 2 of cuda for llms: "your first cuda program".

- remember this line we saw yesterday?

    ```c
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    ```

- let's explain what this is all about...

- cuda organizes threads into a hierarchy: a "grid" has blocks, "blocks" contain threads, and "threads" are just threads! :)

- the book uses a really excellent analogy for describing the hierarchy: think of it as an apartment complex:

- the "grid" is the entire complex. 

- each block is a single floor (blockIdx.x). 

- and each thread is a single room on that floor (threadIdx.x).

    ![Grid, blocks, threads](images/grids-blocks-threads.png)

- so coming back to the index `i` above, this gives us a 1d global thread index that we can use to uniquely assign a piece of data within our kernels. here, `blockdim.x` is the total number of threads in a block.

- here is the thing... before launching a cuda kernel, we need to decide how many threads and blocks we need. this is a really important decision, and it sometimes takes profiling to get it right. a resonable place to start is here:

    ```c
    int threadsPerBlock = 256;
    int blocksPerGrid = (n + threadsPerBlock - 1) / threadsPerBlock;
    ```

- `blocksPerGrid` rounds up so we have enough threads for all `n` elements. for example, 1,100 elements with 256 threads per block need 5 blocks.

    ```text
    (1100 + 256 - 1) / 256 = 5 blocks
    256 * 5 = 1280 threads
    1280 - 1100 = 180 extra threads
    ```

- note that we ended up with 180 extra threads. this is why you sometimes see bounds checks in cuda programs, such as if (i < n), to prevent threads from accessing invalid memory (out-of-bounds).

    ![Boundary Check](images/boundary-check-in-2d.png)

- we can also launch kernels with a 2d configuration, as follow:

    ```c
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid(
        (W + threadsPerBlock.x - 1) / threadsPerBlock.x,
        (H + threadsPerBlock.y - 1) / threadsPerBlock.y
    );
    ```

- and for accessing the indexes:

    ```c
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    ```

- 3d works the same way... give `dim3` a third value for depth, then calculate the z index with `blockidx.z * blockdim.z + threadidx.z`.

- finally, there are situations when is useful to flatten an array into row-major order, in other words going for 3d to 1d. you can use the following formula to do that:

    ```c
    int idx = z * (H * W) + y * W + x;
    ```

- it's usually not a good idea to just memorize a formula, so let's try to understand where this comes from.

- every time you move a step in `z` you moves past a complete matrix, so that's why the step is of size `H * W` elements. 

- in the same manner, every step in `y` moves past one complete row, so that's `W` elements. 

- lastly, you just add `x` the current column. that's where `z * (H * W) + y * W + x` comes from.

    ![3D indexing and flattening](images/3d-indexing-and-flattening.png)

### Day 30

- today i started chapter 3 of cuda for llms: "naive kernels".

- this chapter is an introduction to many fundamental operations in deep learning, the goal of the author is not optimize kernels, is guide us to write simple and correct kernels first.

- the book explains that writing "correct" cuda kernels is not a trivial task... i agree with this statement. remember: "good programming is hard, bad programming is easy," -- mike acton.

- writing programs that makes a gpu go brrr is not easy, which is why is fun :)

- the author suggest that it helps to first write a cpu version that you can use to verify the results of your kernel(s).

- so... first implement on cpu, then implement on gpu, finally verify...

    ![Matrix Add: CPU vs GPU](images/matrix-add-cpu-vs-gpu.png)

- the first of the fundamental operations is matrix transpose.

- a matrix transpose is really just a data reshaping operation, this means the same physical memory can be interpreted with different logical layouts.

- this is super useful because, when multiplying against a matrix transpose, you don't need to actually materialize the transpose, but instead navigate the indexes in a different order. the image below should make this clear.

- if you don't know what i mean by materializing the matrix, it means actually allocating a matrix in vram using cudamalloc. remember what we learned about the memory pyramid? this means going all the way down in the pyramid, which is not cheap...

    ![Matrix Transpose](images/matrix-transpose.png)

- the second fundamental operation is gemm, which stands for general matrix multiply.

- gemm is the main resposible for all the cat generated videos you see on your X feed :)

- joke aside... this operation is at the heart of modern deep learning. from mlps, attention, etc. 

- for gemm, there is a naming convention for the matrices: `K` is the dimension that both matrix `A` and matrix `B` share.

    ```text
    A -> M x K
    B -> K x N
    C -> M x N 
    ```

- in simple terms gemm, is just take a row from `A` and a column from `B`, compute their dot product, and put the result in the matching cell of `C`. we repeat this for every row and column pair and we're done...

- for the cpu version we need two outer loops for the (row, col) pairs, for the cuda kernel we can do this with our besty the global indices: 

    ```c
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    ```

- the cool thing about the kernel is that all cells are computed in parallel, see the power? instead of having one cpu thread loop and calculate the dot products for all cells...


    ![GEMM: CPU vs GPU](images/gemm-cpu-vs-gpu.png)

### Day 31

- today i finished chapter 3 of cuda for llms: "naive kernels".

- continuing with the fundamental operations, we have softmax.

- softmax is a normalization method. its goal is to take arbitrary real valued scores (logits) and transform them into probabilities, where each element is between 0 and 1.

- when implementing softmax, you have to be careful when calling `exp` with large values, because this can cause overflow. 

- so you want a softmax that is "numerically stable", a fancy way to say you want a softmax that works... :)

- how do you make softmax numerically stable? find the largest input value, then subtract it from each input before calling `exp`, like this `exp(val - max_val)`. this avoids overflow without changing the final probabilities.

    ![Stable Softmax](images/stable-softmax.png)

- then we have convolutions...

- convolution is a downsampling operation that helps neural networks find patterns in the given data, edges, textures, etc. 

- convolutions come in multiple dimensions: 1d, 2d, 3d, etc.

- the way convolutions work is by sliding a filter (a.k.a. the kernel) across the given input. at each position, you need to compute the dot product between the filter and the region that overlaps with the filter.

    ![Convolution 2D: CPU vs GPU](images/conv2d-cpu-vs-gpu.png)

- finally, we have max pooling. this one is just like a convolution, but instead of computing a dot product, you just take the largest value in each window.

    ![Convolution and Max Pooling](images/conv-vs-max-pooling.png)

- one more thing... if you want to learn more, i recommend trying the leegpu problems: 1d convolution, 2d convolution, 3d convolution, max pooling, and softmax, since those are the most relevant to this chapter. in my 100 days cuda series there are explanations in case you get stuck. 

- try working through each problem before looking at the solution. even if your code is a bit messy, figuring it out yourself helps the ideas stick. then, when you compare your solution with the "real" solution, you can spot simpler ways to do things and understand why they work.

- remmeber... never, never, never let someone spoil a nice problem for you, always try on your own first! that grinding is the best opportunity to take your thinking to the next level. 

### Day 32

- today i started chapter 4 of cuda for llms: "training and verifying neural nets in raw cuda".

- from what i can see, this is where the meat of the book starts. this chapter should take a little bit longer since there are a few hands-on exercises. anyway... it does not make sense to speedrun the book!

- since we are going to implement a neural network from scratch in cuda, we need a way to verify that what we implement is correct. the book recommends creating a sample pytorch implementation as baseline.

- this makes a lot of sense, pytorch is battle tested library, if our solution output similar values we can be pretty confident it works.

- so the first part of the chapter is how to implement a multilayer perceptron (mlp) for mnist. 

    ![MNIST MLP](images/mnist-mlp.png)

- mnist if you never heard of is kind of the "hello world" of computer vision, you are given 28 x 28 pixel images with handwritten digits, and the goal is to predict the actual digit it represents (0-9).

- one of the challenges when doing this kind of multi-language implementations is to make sure the different versions can be compare. 

- the book explains that to compare among different implementations, for example pytorch, numpy, c and cuda, we should consider the following:

- first, we replace the default pytorch weight initialization with our own "kaiming he" initialization. this way, all four implementations initialize their weights the same way.

- then we compare the loss curves. the weights won't match exactly because each version uses a different random number generator... even with the same initialization scheme.

- if you're wondering what is kaiming he? it is a weight initialization scheme that helps prevent vanishing and exploding gradients during training. 

- "exploding" here means the gradients get so large that each update changes the weights too much, making training unstable.

    ![Kaiming He initialization](images/kaiming-he-init.png)

- finally, we need a training loop that also tracks how long each part takes: the forward pass, calculating the loss, and computing the gradients...

- alright, let's leave here today... tomorrow we will focus on the implementation. i will try to break down the most important parts of the pytorch baseline implementation.

### Day 33

- today we continue with chapter 4 of cuda for llms: "training and verifying neural nets in raw cuda".

- the main focus today was the python baseline implementation.

- i followed the code in the book, and since i wanted to learn a bit from what was written, i rewrote it by hand. 

- this is a bit waste of time... but doing that you're forced to pay more attention when writing each line.

- nevertheless, a lot of what is in there is boiler plate... once you write once is pretty much the same each time.

- [the script](books/cuda_llms/4_mnist/v1.py) has four main parts: load data, build the model, train, and evaluate.

    ![MNIST Training](images/mnist-training.png)

- so the sequence of steps goes as follow:

- first, we load the mnist images and labels. the book provided a [script](books/cuda_llms/4_mnist/v0.py) to download a dataset of 10,000 images.

- we don't use the image as they are we first normalize them using the following code:

    ```python
    mean, std = 0.1307, 0.3081
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std
    ```

- so here subtracting the mean centers the pixel values around zero, and dividing by the std dev. puts them on a "nice" scale. this helps keep training stable...

    ![MNIST Normalize](images/mnist-normalize.png)


- second, we build the mlp. we take each 28 x 28 image and flatten it into 784 pixel values. these go through a hidden layer with 128 neurons, then relu... and finally an output layer that gives us 10 scores, one for each digit.

    ```python
    class MLP(nn.Module):
        
        def __init__(self, in_features, hidden_features, num_classes):
            super(MLP, self).__init__()
            self.fc1 = nn.Linear(in_features, hidden_features)
            self.relu = nn.ReLU()
            self.fc2 = nn.Linear(hidden_features, num_classes)

        def forward(self, x):
            x = x.reshape(x.shape[0], 28 * 28)
            x = self.fc1(x)
            x = self.relu(x)
            x = self.fc2(x)
            return x
    ```

- third, we implement the training loop to calculate the loss for each batch. 

- we use the sgd optimizer to update the weights, with a learning rate of 0.01.

- in case you don't know, sgd (stochastic gradient descent) uses the gradients to nudge the weights in a direction that should reduce the loss. the learning rate, 0.01 here, controls how big each step is.

    ```python
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    ```

- finally, we check the model on the test images with gradients turned off. this is because we don't need to run the backward pass for making predictions... the highest score gives us the predicted digit, which we compare with the label to calculate accuracy.

- ah, important... pytorch has `model.eval()`, which puts the network in evaluation mode (for doing inference), and `model.train()`, which puts the model in training mode. see the image below to understand the differences.

    ![train mode vs eval mode](images/pytorch-model-train-vs-model-eval.png)

### Day 34

- today we continue with chapter 4 of cuda for llms: "training and verifying neural nets in raw cuda".

- so now that we have a python baseline implementation, we're ready for the next part backpropagation.

- but... before diving in backpropagation, let's make sure the neural network basics are clear.

- let's imagine for a second a graph with nodes and edges. if you have trouble to imagining it... all good, see image below :)

- the network neurons are the nodes. this includes the input, the hidden state, and the output vector.

- the weight matrices are the edges of that graph. why is that the case? you can think of a matrix as a mapping between rows and columns: each cell is a weight connecting two neurons.

- how about activations? those are usually nonlinear functions applied to each neuron element by element. they are usually applied to the hidden states (intermediate nodes) to stop stacked layers from collapsing into a single linear layer.

- for a multilayer perceptron, when we say it has two layers, that means it has two weight matrices (w1, w2).

    ![Network Anatomy](images/network-anatomy.png)

- ok... so now that we know how a network is put together, how do we figure out which weights to change? that's where backpropagation comes in.

- backpropagation is a elegant application of the calculus chain rule. 

- the chain rule let us calculate how any given weight affects the final loss by "propagating" the gradient backward. 

- backpropagation is basically how a neural network assigns blame for a bad guess... 

- starting from the final error, the loss, it works "backward" layer by layer, using the values it saved on the way forward, to figure out exactly which way to nudge every weight so next time around the model can make better guesses.

    ![Forward, Backward, Update](images/forward-backward-update.png)

- for example in `z = 2*w1 + 3*w2 + 1`, `dz/dw1 = 2` tells us how `z` changes when only w1 changes. basically, if we increase `w1` by `1`, `z` goes up by `2`, assuming `w2` stays the same.

- our multilayer perceptron (mlp) it uses two linear layers, a linear layer is of the form `Y = XW + B`, for those kind of layers the gradients are given by formulas below, we can use those to calculate our backward pass.

    ```python
    dL/dW = X^T @ (dL/dY)
    dL/db = sum(dL/dY, axis=0)
    dL/dX = (dL/dY) @ W^T
    ```

- finally, during training is really important to monitor the "magnitude" of your gradients. 

- if they become really big (exploding) or really small (vanishing), they can "mess up" the learning process. you can do this with code, makes a lot of sense to check as training progress.

- this is fine for today, we're not done with backpropagation... we will continue tomorrow, stay around!

### Day 35

- today we continue with chapter 4 of cuda for llms: "training and verifying neural nets in raw cuda".

- on day 33 we implemented a multilayer perceptron (mlp) using pytorch.

- this is mostly fine, but... pytorch autograd magic takes care of a lot code for us, normally this is great, but for "deep" learning this is not ideal.

- i'll walk you through a few interesting parts of the numpy implementation. for the full code, check my repo below or the book cuda for llms.

- if you're a pytorch sage, this line is probably familiar to you. this one was a bit cryptic, so i had to do my homework :)

    ```python
    # (10000, 784) -> (10000, 1, 28, 28)
    X_train = X_train.reshape(-1, 1, 28, 28)
    ```

- this reshapes our training set from `(10000, 784)` to `(10000, 1, 28, 28)`. that is 10,000 images, each with one channel and 28x28 pixels. the -1 here means numpy figure out the number missing...

    ![reshape](images/reshape.png)

- just like with pytorch, we use kaiming he weight initialization:

    ```python
    def initialize_weights(input_size, output_size):
        # fan_in  - input_size
        # fan_out - output_size
        scale = np.sqrt(6.0 / input_size)
        return (np.random.rand(input_size, output_size) * 2.0 - 1.0) * scale
    ```

- here `np.random.rand` gives us random values between [0, 1]. we double them and subtract one to get values between [-1, 1], then we multiply by `scale`, which depends on how many input neurons we have (a.k.a. `fan_in`).

    ![fan-in and fan-out](images/fan-in-fan-out.png)

- another block of code that caught my eye was the numpy softmax (logits -> probs) implementation:

    ```python
    def softmax(x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    ```

- with `axis=1` we reduce across the columns of each row. note that we also avoid overflow by subtracting the row max.

- `keepdims=True` keeps the result as a column so numpy can apply the broadcast correctly. for example we will get a shape `(3, 1)`, instead of something like `(3,)`.

    ![Numpy Axis](images/axis-0-and-axis-1.png)

- this line looks really "innocent" but numpy is doing a lot for you...

    ```python
    def linear_forward(x, weights, bias):
        return x @ weights + bias
    ```

- here `@` multiplies the matrices `x` and `weights` and `+` adds the bias.

- finally, we have the linear backward pass, where we use the chain rule to calculate three gradients: `grad_weights`, `grad_bias`, and `grad_input`.

    ```python
    def linear_backward(grad_output, x, weights):
        # dL/dW = X^T @ dL/dY
        grad_weights = x.T @ grad_output

        # dL/db = sum(dL/dY) across the batch
        grad_bias = np.sum(grad_output, axis=0, keepdims=True)

        # dL/dX = dL/dY @ W^T
        grad_input = grad_output @ weights.T

        return grad_input, grad_weights, grad_bias
    ```

- here the `.T` is the numpy way of getting the transpose of a matrix.

    ![Backward Pass Linear Layer](images/backward-pass-of-linear-layer.png)

### Day 36

- today we continue with chapter 4 of cuda for llms: "training and verifying neural nets in raw cuda".

- this time we're going over the [c implementation](books/cuda_llms/4_mnist/v3.c) of mnist. for some reason, c is easier to read for me. it's probably because it's one of the first languages i learned, so it feels like home...

- one cool thing of c is that is difficult to do "magic" there is no operation overloading so thinks looks as they are not more, no less. is both a blessing and a curse... 

    ![C MNIST](images/c-mnist.png)

- so for the c version, we have no classes, but structs and method calls. the mlp is defined as follows:

    ```c
    typedef struct {
        float *weights1;
        float *weights2;
        float *bias1;
        float *bias2;
        float *grad_weights1;
        float *grad_weights2;
        float *grad_bias1;
        float *grad_bias2;
    } MLP;
    ```
- we allocate memory for the neural network with `malloc`, and hopefully remember to call `free` afterwards...

    ```c
    nn->weights1 = malloc(INPUT_SIZE * HIDDEN_SIZE * sizeof(float));
    nn->weights2 = malloc(HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float));
    nn->bias1 = malloc(HIDDEN_SIZE * sizeof(float));
    nn->bias2 = malloc(OUTPUT_SIZE * sizeof(float));
    nn->grad_weights1 = malloc(INPUT_SIZE * HIDDEN_SIZE * sizeof(float));
    nn->grad_weights2 = malloc(HIDDEN_SIZE * OUTPUT_SIZE * sizeof(float));
    nn->grad_bias1 = malloc(HIDDEN_SIZE * sizeof(float));
    nn->grad_bias2 = malloc(OUTPUT_SIZE * sizeof(float));
    ```

- loading the data requires a bit more work, since there aren't convenient methods. so first, we open a file descriptor with `fopen` and then read it with `fread`:

    ```c
    void load_data(const char *filename, float *data, int size) {
        FILE *file = fopen(filename, "rb");
        if (!file) {
            fprintf(stderr, "Error opening file: %s\n", filename);
            exit(1);
        }
        
        size_t read_size = fread(data, sizeof(float), size, file);
        if (read_size != size) {
            fprintf(stderr, "Error reading file: %s\n", filename);
            exit(1);
        }
        fclose(file);
    }
    ```

- we initialize the weights as we did yesterday with kaiming he weight initialization, now instead to get that range between [0, 1] we use the expression `rand() / RAND_MAX`.

    ```c
    void initialize_weights(float *weights, int input_size, int output_size) {
        float scale = sqrtf(6.0f / input_size);
        for (int i = 0; i < input_size * output_size; i++) {
            weights[i] = scale * ((float)rand() / RAND_MAX * 2.0f - 1.0f);
        }
    }
    ```

- if you compare it with the two-line softmax in numpy, the c version is quite verbose. this is because we don't have those "fancy" vectorized expressions here, and we have to grind through loops... we're also including the batching dim. in the code: 

    ```c
    void softmax(float *x, int batch_size, int size) {
        for (int b = 0; b < batch_size; ++b) {
            // find the row max
            float max_val = x[b * size];
            for (int i = 1; i < size; ++i) {
                if (x[b * size + i] > max_val) {
                    max_val = x[b * size + i];
                }
            }
            // subtract the max, stability!
            float sum = 0.0f;
            for (int i = 0; i < size; ++i) {
                x[b * size + i] = expf(x[b * size + i] - max_val);
                sum += x[b * size + i];
            }
            // divide by the sum to get probs.
            for (int i = 0; i < size; ++i) {
                x[b * size + i] = fmaxf(x[b * size + i] / sum, 1e-7f);
            }
        }
    }
    ```

- if you look at the code, you may notice there are three matmul functions, one for each transpose variation. we could have avoided this by using c++ templates. we could use one template and choose which input to transpose at compile time. so instead of this:

    ```c
    void matmul_a_b(...)  // A @ B
    void matmul_a_bt(...) // A @ B^T
    void matmul_at_b(...) // A^T @ B
    ```

- something like this: if `t_a` is true, we do all the transpose logic. similarly if `t_b` is true:

    ```cpp
    template <bool t_a = false, bool t_b = false>
    void matmul(...)
    ```

    ![Matmul Template](images/matmul-template.png)

- finally, on my machine, the c version took 19 seconds to train on the cpu, while pytorch took just 2 seconds on the gpu. pretty big difference.

- tomorrow we will continue with the cuda version, stay around! :)

### Day 37

- today we continue with chapter 4 of cuda for llms: "training and verifying neural nets in raw cuda". 

- the focus today is the [cuda implementation](books/cuda_llms/4_mnist/v4.cu) of mnist.

- since we implemented the c version yesterday, this time around we only needed to translate the cpu functions to cuda kernels.

- the book is keeping the kernels naive for now, so for a lot of them it was enough to replace for-loops with global ids, like the one below:

    ```c
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    ```
- if we were doing optimized kernels, this probably would not be the case, since optimized cuda often looks quite different from a cpu implementation.

- to give you a sense of how the cuda solution looks, i created an image that shows the code organization.

    ![How the CUDA MLP code is organized?](images/how-the-cuda-mlp-code-is-organized.png)

- one of the challenges with this implementation is that you have to move memory around. for example, the weights are initialized on the cpu, because rand() is a c library function that only exists on the host. once that is done, we move them to the gpu using cudaMemcpy (host -> device).

- it is interesting to see what memory lives where, so for instance the neural network layers they need to fit in the gpu vram, so those are copied to the device memory, but the data is never copied in one go, instead, it's copied over in batches, processed in the gpu and then sent back to the cpu, and so on.

    ![Where does the memory live?](images/cuda-mlp-where-does-memory-live.png)

- one thing to note in this implementation is we have a lot of kernel launches, remember this is a naive approach... an optimization for the future is to merge as many kernels as we can in a "big fat" kernel.

    ![CUDA MNIST Kernel Launches](images/cuda-mnist-kernel-launches-in-one-training-step.png)

- performance-wise this implementation is way faster than the cpu we showed yesterday. on my machine it ran in about 2 seconds, while the cpu version took 19 seconds.

- finally, cuda calls return an error code that is probably not a good idea to ignore... the `CUDA_CHECK` macro wraps each cuda call and if something goes wrong, prints the file, line number and error message:

    ```c
    CUDA_CHECK(cudaMalloc(&nn->weights1, INPUT_SIZE * HIDDEN_SIZE * sizeof(float)));
    ```

### Day 38

- today we finally finished chapter 4 of cuda for llms: "training and verifying neural nets in raw cuda". 

- man, this one was a long chapter...

- in most cases, we should look for pre-optimized kernels when building a deep learning application. nvidia has libs like cublas, cudnn and cutlass for this.

    ![NVIDIA Deep Learning Libraries](images/nvidia-libs-deep-learning.png)

- cublas is a cuda implementation of blas (basic linear algebra subprograms). so for the matmul kernels we wrote yesterday, we can use optimized routines from this library.

- for neural network operations like convolutions, pooling and activations, we have cudnn, short for cuda deep neural network library.

- cutlass (cuda templates for linear algebra subroutines and solvers) gives us cuda c++ templates to build efficient matrix operations.

- cublas and cudnn are not open source. for those we only get shared object files to link with our source code. cutlass, on the other hand, provides source-level templates that are highly customizable.

- it's important to keep in mind that cutlass is the go to option when you want to optimize matrix operations for newer gpu architectures like hopper and blackwell. so if you're targeting the latest hardware, think cutlass...

- same as yesterday, we build on the previous solution, the cuda one, and improve it... this time we replace some of the handwritten kernels with optimized [cublas kernels](books/cuda_llms/4_mnist/v5.cu).

- the first step is to include the cublas header, without this we can't use the cublas functions.

    ```c
    #include <cublas_v2.h>
    ```

- we also add `CUBLAS_CHECK` to catch cublas errors, just like `CUDA_CHECK` does for cuda calls.

- all our matmul kernels (such as `matmul_a_b`) are now replaced with calls to `cublasSgemm`. for example:

    ```c
    CUBLAS_CHECK(cublasSgemm(nn->cublas_handle, CUBLAS_OP_N, CUBLAS_OP_N,HIDDEN_SIZE, batch_size, INPUT_SIZE, &alpha, nn->weights1, HIDDEN_SIZE,input, INPUT_SIZE, &beta, hidden, HIDDEN_SIZE));
    ```

- ah one extremely important detail... cublas follows the fortran/blas convention of storing matrices column by column (column-major). c and c++ arrays store them row by row (row-major). so cublas sees the same data as a transposed matrix! 

- so how to handle this...

    ```text
    what we want    : C = A * B
    what cuBLAS sees: C^T = B^T * A^T
    how to fix      : reverse the input order (B, A) and swap dimensions m and n
    why it works    : (A * B)^T = B^T * A^T
    ```

    ![cublasSgemm](images/cublassgemm.png)

- finally, for the weight updates we use `cublasSaxpy`, which adds a scaled vector to another `y = alpha * x + y`. this is done as follows:

    ```c
    const float neg_lr = -LEARNING_RATE;
    CUBLAS_CHECK(cublasSaxpy(nn->cublas_handle, INPUT_SIZE * HIDDEN_SIZE, &neg_lr, nn->grad_weights1, 1, nn->weights1, 1));
    ```
    ![cublasSaxpy](images/cublassaxpy.png)

- just in case you're wondering what that "axpy" thing means...

- it's just `a * x + y`. the letter before it tells us the data type:

    ```text
    Saxpy: single precision (float)
    Daxpy: double precision (double)
    Caxpy: complex float
    Zaxpy: complex double
    ```

### Day 39

- today we started chapter 5 of cuda for llms: "transformer inference in CUDA".

- the focus of the chapter is to implement a minimal transformer with pytorch and cuda.

- we will use pytorch bindings so we can bring our custom c++ kernels into the pytorch world, pretty cool ha! :)

- today we'll focus on the binding setup for pytorch, let's begin...

- remember... our first goal is to call our custom cuda kernels from python.

- to do that, we use `CUDAExtension` from pytorch in `setup.py` to build our cuda kernels and c++ bindings into a module we can import from python.

    ![Build CUDA Extension](images/build-cuda-ext.png)

- so besides `setup.py`... what other files do we need?

- we need `.cu` files for the cuda kernels and a c++ binding file to make those functions available in python. the book calls it `binding.cpp`, but we can choose our own names and folders, as long as `setup.py` points to the right files.

- pytorch build tools take care of the compiler setup and linking for us, but we need a c++ compiler and the cuda toolkit installed first. then we run `pip install -e .` to build and install our module.

- remember we said that `binding.cpp` is the c++ file that connects our cuda functions to python. in that file we have to include `torch/extension.h` to get access to pytorch tensor types, error checks, and `pybind11`.

- btw... `pybind11` is a library that lets us call c++ functions from python.

- going back to `binding.cpp`, we use `PYBIND11_MODULE` to define our python module, then `m.def()` to add the c++ functions we want to call from python, for example:

    ```cpp
    PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
        m.def("matmul_fwd", &matmul_fwd, "MatMul forward");
        m.def("matmul_bwd", &matmul_bwd, "MatMul backward");
        // ...
    }
    ```

    ![Binding C++ CUDA to Python](images/binding-cuda-cpp-python.png)

- one detail to watch out for with multiple gpus... the current cuda device might not be the one holding our input tensor.

- `CUDAGuard` makes sure we launch the kernel on the gpu where the input tensor lives, then switches back to the previous gpu when the function returns.

- finally, on the python side, a small wrapper calls `.contiguous()` on the inputs so our matmul kernel gets the row-major layout it expects.

    ```python
    def matmul(A, B):
        A = A.contiguous()
        B = B.contiguous()
        return ext.matmul_fwd(A, B)
    ```

- if an input is already contiguous, nothing gets copied. otherwise, `.contiguous()` makes a copy with the layout we need.

    ![From Pytorch Tensors to CUDA Kernels](images/from-pytorch-tensors-cuda-kernels.png)

### Day 40

- today we continue with chapter 5 of cuda for llms: "transformer inference in cuda".

- the plan is to get comfortable with the transformer basics first, then in the coming days we will walk through the code step by step.

- so to train our transformer we need data... well data plus expensive gpus!

- we're using the dataset the book proposes: "the wonderful wizard of oz". the novel is already in the public domain, so no one is getting sued here :)

- for simplicity the book does tokenization at the character level, which means every character in the text is a token. 

- this is actually a good approach, we don't need to get "fancy" with the tokenizer just yet, and we can always improve it later if we want...

- since python is going to be our "glue" language, all the logic will be written in python, and only the low level kernels will be cuda, so keep that in mind: python is the puppet master, cuda is our puppet :)

- there are a few transformer concepts that need to be clear before we can move forward: head, multihead attention, block (or layer) and model.

- you can think of a "head" as one way of looking at the tokens and figuring out which ones matter to each other. this is done using "attention".

- with "multihead attention" we have several heads looking for different patterns at the same time... then combine what they find.

- now if we put that attention together with a feed forward network, skip connections and normalization, and we get a "block (or layer)".

- and the "model" is all of this working together... we give it some tokens, and it predicts "something"...

    ![Transformer Key Terms](images/transformer-key-terms.png)

- finally, you might have seen tensor shapes that looks as follow `(B, T, C)`... and nop, we're not talking about bitcoin! :)

- those stand for batch size (B), sequence length (T), and channels or embedding dimension (C)... 

- so:

- `B` is how many sequences we process at once.

- `T` is how long each sequence is.

- `C` is how many numbers we use to represent each token.

    ![Tensor Dims](images/tensor-dims.png)

### Day 41

- today we continue with chapter 5 of cuda for llms: "transformer inference in cuda".

- yesterday we saw some of the important terms for transformer networks, today let's have a look at the architecture.

- sometimes it's difficult to wrap your head around neural networks in general because there are so many nested abstractions... basically, each part has more parts inside it.

- let's take the transformer architecture as an example...

- so a decoder block combines normalization layers, multihead attention, a feed forward network and residual connections...

- then inside multihead attention, we have several attention heads, each working with its own slice of the `Q`, `K`, `V` matrices, before we combine their outputs.

- the feed forward network also breaks down into smaller parts: a linear layer, followed by gelu, then another linear layer...

- see what i mean? we keep zooming in... the image below should help a little bit. 

    ![Transformer](images/transformer.png)

- we can't talk about transformers and leave attention out... so, attention please :)

- we start by turning each token into queries (Q: what i'm looking for), keys (K: what i match) and values (V: what i can share).

- so that first matmul `Q @ K.T` is just a bunch of dot products between each query and every key, giving us similarity scores... bigger score, stronger match. we divide by `sqrt(d_k)` so the scores don't get too large before softmax.

- during training we have all the tokens, but seeing future ones would give away the answer... 

- so the solution is to use a causal mask which sets future token scores to `-inf` before softmax, giving them zero weight, remember `exp(-inf) = 0`.

- then we multiply those softmax probabilities by `V`, using them as weights... this blends the values (one more blend...) into a new representation for each token.

- ok... so how about all those attention heads? each one works with its own slice of Q, K and V and can learn different patterns from our data.

- finally, the book explains that training is dominated by GEMM operations, while inference is dominated by GEMV ones. why is that?

- so during training we already have all the tokens, so we can process them together with matrix to matrix multiplications (GEMM). 

- during inference, we are generating a single sequence, we only get one new token at a time, so is matrix to vector multiplications (GEMV).

    ![Why is training GEMM and inference GEMV?](images/training-gemm-inference-gemv.png)

### Day 42

- today we continue with chapter 5 of cuda for llms: "transformer inference in cuda".

- our focus today is on the pytorch code, i'm going to try my best to simplify the not so obvious parts of the code.

- first please take a look at the image below, "model configuration", it will make the full configuration of the model we're building clear.

    ![Model configuration](images/model_configuration.png)

- we're starting today with the model head node, `PytorchHead`:

    ```python
    class PytorchHead(nn.Module):
        # head_size = 32
        # n_embd = 128
        # block_size = 64 (context window)
        def __init__(self, head_size):
            super().__init__()
            # W_k - (128, 32)
            self.key = nn.Linear(n_embd, head_size, bias=False)
            # W_q - (128, 32)
            self.query = nn.Linear(n_embd, head_size, bias=False)
            # W_v - (128, 32)
            self.value = nn.Linear(n_embd, head_size, bias=False)
            # causal attention mask
            self.register_buffer("mask", torch.tril(torch.ones(block_size, block_size)))
    ```

- here we create three linear layers with dimensions 128x32, `W_k`, `W_q` and `W_v`. those are learnable parameters, which means during training we're going to find gradients for them and tweak them to find the values that minimize the loss.

    ```python
    self.my_var = nn.Linear(n_embd, head_size, bias=False)
    ```

- note those linear layers have no bias. remember a linear layer normally looks like this `x @ W + b`, those above look like this instead `x @ W`.

- important as well is the line with the `register_buffer`, we're creating a mask to later use in the forward pass. we use the function [torch.tril](https://docs.pytorch.org/docs/2.15/generated/torch.tril.html) to get the lower triangle only, we will use this for the causal mask.

    ![PytorchHead __init__](images/pytorch-head-init.png)

- finally, we have the forward pass for the `PytorchHead`:

    ```python
    class PytorchHead(nn.Module):

        # def __init__(self, head_size):
        # ...

        def forward(self, x):
            q = self.query(x)
            k = self.key(x)
            v = self.value(x)
            weights = q @ k.transpose(-2, -1) * (k.size(-1) ** -0.5)
            weights = weights.masked_fill(
                self.mask[:weights.size(-2), :weights.size(-1)] == 0,
                float("-inf"),
            )
            return weights.softmax(dim=-1) @ v
    ```

- in the first three lines, we take our input vector `x` and do three matrix multiplications (projections, for the fancy ones):

    ```python
    k = x @ W_k
    q = x @ W_q
    v = x @ W_v
    ```

- `k.transpose(-2, -1)` is super confusing if you see it for the first time. turns out it's doing a transpose but only on the last two dims, so for example if you have a matrix with dims `(16, 64, 32)`, you get `(16, 32, 64)`. this is useful because sometimes you don't want to mess with the batch dim... but transpose an individual item.

- can you guess what this expression `k.size(-1)` means? that one is for the size of the last dimension, for example:

    ```text
    dim index     -3       -2          -1
    dim size      16       64          32
    meaning       batch    tokens      head_size

    k.size(-1) = 32  -> size of the last dimension
    ```
- how about this `masked_fill`? not so readable right? take a look at the image below... we use the causal mask to set everything above the diagonal to `-inf`, then run softmax across each row with `.softmax(dim=-1)`. finally, we use those weights to mix the values in `v`.

    ![PytorchHead Forward](images/pytorch-head-forward.png)

### Day 43

- today we continue with chapter 5 of cuda for llms: "transformer inference in cuda".

- yesterday we looked at `PytorchHead`. those heads are not used in isolation, but in the context of another node `PytorchMultiHeadAttention`:

    ```python
    class PytorchMultiHeadAttention(nn.Module):
    
        def __init__(self, num_heads, head_size):
            super().__init__()
            
            self.heads = nn.ModuleList([
                PytorchHead(head_size) for _ in range(num_heads)
            ])
            self.proj = nn.Linear(head_size * num_heads, n_embd)

        def forward(self, x):
            return self.proj(torch.cat([head(x) for head in self.heads], dim=-1))
    ```

    ![Pytorch MultiHead](images/pytorch-multihead.png)

- here `nn.ModuleList` holds our heads, so pytorch can track their weights during training. remember that each attention head has its own learnable `W_k`, `W_q` and `W_v`.

- the function `torch.cat` has one job: to join tensors... if you know your linux, you know `cat file1 file2` joins both files into one stream. `torch.cat` does something similar with tensors.

- but it is not exactly the same... since tensors have dimensions, we need to specify how we are concatenating them, and `dim=-1` tells it to do this join on the last dimension. the image below should make the usage of `torch.cat` clear.

    ![torch.cat](images/torch-cat.png)

- finally, we have `PytorchFeedForward`. if you still remember the picture we showed on day 41, the feed forward network comes right after the multihead attention. they are both part of the decoder block.

    ```python
    class PytorchFeedForward(nn.Module):
        def __init__(self, n_embd):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_embd, 4 * n_embd),
                nn.GELU(),
                nn.Linear(4 * n_embd, n_embd),
            )

        def forward(self, x):
            return self.net(x)
    ```

- not much to explain here, we have a linear layer, followed by a gelu activation, followed by another linear layer.

- what is worth explaining is why we need this node in the first place... why after the multihead attention do we have to put this feed forward thing? 

- according to my research, attention lets tokens share information, but this information still has to be put together somehow, and this is the role the feed forward node plays.

- an important point to note: the feedforward node multiplies the embedding dim by four. that means it goes 4x on that dim, so 128 -> 512, and then projects back down... this is to help the model learn "richer" nonlinear feature combinations.

    ![Pytorch FeedForward](images/pytorch-feedforward.png)

### Day 44

- today we continue with chapter 5 of cuda for llms: "transformer inference in cuda".

- yesterday we explained the nodes `PytorchMultiHeadAttention` and `PytorchFeedForward`, now we have everything we need to define the `PytorchBlock`.

    ```python
    class PytorchBlock(nn.Module):
        def __init__(self, n_embd, n_head):
            super().__init__()
            head_size = n_embd // n_head
            self.attn = PytorchMultiHeadAttention(n_head, head_size)
            self.ff = PytorchFeedForward(n_embd)
            self.ln1 = nn.LayerNorm(n_embd)
            self.ln2 = nn.LayerNorm(n_embd)

        def forward(self, x):
            x = x + self.attn(self.ln1(x))
            return x + self.ff(self.ln2(x))
    ```

- here the job of `nn.LayerNorm` is to keep the token numbers on a "stable" scale, note we're normalizing across the last dimension, the embedding dimension (C). 

- btw, if you would like to learn more about layernorm, on day 41 of my cuda series we implemented this algorithm in cuda: https://github.com/pavelsimo/100-days-of-cuda#day-41

- the complexity of this node is mostly in the forward pass, note here we're adding x, this is called a residual connection (or skip connection).

- why do we need residuals? mostly for information "preservation", since we're adding back the "x" the network focuses on what needs to change instead of learning a new representation...

    ![Pytorch Block](images/pytorch-block.png)

- ok... so now we finally have all the blocks needed for the transformer node, time to put all the pieces together, in a way this is like playing with lego :)

    ```python
    class PytorchTransformer(nn.Module):
        def __init__(self, vocab_size):
            super().__init__()
            self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
            self.position_embedding_table = nn.Embedding(block_size, n_embd)
            self.blocks = nn.Sequential(
                *(PytorchBlock(n_embd, n_head) for _ in range(n_layer))
            )
            self.ln_f = nn.LayerNorm(n_embd)
            self.lm_head = nn.Linear(n_embd, vocab_size)
    ```

- we have two `nn.Embedding` tables, `token_embedding_table` and `position_embedding_table`. 

- `nn.Embedding` is one of those learnable things... gradients, loss all that :)

- the `token_embedding_table` in particular is a mapping from each token to a learnable embedding vector, this means for each token our model is going to learn a vector that represents that token in the vocabulary.

- the `position_embedding_table` similarly learns an embedding vector, but this time for each position `(0, 1, 2, 3, etc.)` rather than each token. this is why the table has `block_size` as its first dimension, since our context length determines the maximum number of positions we can have in a sequence.

- `nn.Sequential` we saw this construct in the feedforward network and it ensures those nodes are run in order, if you remember we have 8 decoder blocks.

    ![Pytorch Transfomer: __init__](images/pytorch-transfomer-init.png)

- we will leave the `PytorchTransformer` forward pass for tomorrow, there is a lot to cover there, stay around!


### Day 45

- today we continue with chapter 5 of cuda for llms: "transformer inference in cuda".

- so picking up right where we left off yesterday: the `PytorchTransformer` forward pass:

    ```python
    class PytorchTransformer(nn.Module):
        def forward(self, token_ids, targets=None):
            T = token_ids.size(1)
            tok_emb = self.token_embedding_table(token_ids)
            pos_emb = self.position_embedding_table(torch.arange(T, device=device))
            x = tok_emb + pos_emb
            x = self.blocks(x)
            x = self.ln_f(x)
            logits = self.lm_head(x)

            if targets is None:
                # inference
                loss = None
            else:
                # training
                logits = logits.view(-1, logits.size(-1))
                targets = targets.reshape(-1)
                loss = torch.nn.functional.cross_entropy(logits, targets)

            return logits, loss
    ```

- alright... let's start with the two embedding tables we saw yesterday.

- `torch.arange(T)` is kind of the pytorch version of range. it returns a pytorch tensor that works on both cpu and gpu, so that line gives us a sequence from `[0, T-1]`.

- we pass that sequence to the `position_embedding_table` and get back a table with dimensions 64 x 128:

    ```text
     64 rows (T) = positions in the context window, [0, T-1]
    128 cols (C) = learned values per position
    ```

- `x = tok_emb + pos_emb`. for each token, we add its token embedding to its position embedding, so now each token has information about both its "identity" (what is it?) and its "position" (where is it located?).

- btw, note that `tok_emb` and `pos_emb` vectors have different shapes... pytorch broadcasts the `pos_emb` across all 16 sequences in the batch, without needing to duplicate the `pos_emb` tensor.

- `logits = logits.view(-1, logits.size(-1))`, let's break this down... 

- remember the logits came from the linear layer `self.lm_head = nn.Linear(n_embd, vocab_size)`, which takes 128 inputs and produces 65 outputs. `65` is the vocab size, all the letters of the alphabet in upper case and lower case plus a few symbols.

- so when we say `logits.size(-1)`, we get 65.

- now, `logits.view(-1, 65)`, what does that do? this tells pytorch to figure out the missing dimension. this is only changing the shape, the underlying data is untouched, so that operation takes us from `(16, 64, 65) → (1024, 65)`.

- something similar happens with the line `targets = targets.reshape(-1)`. the reshape function, as the name indicates, changes the shape of the tensor, and `-1` means "i trust you pytorch, calculate the dim. on your own". here we get `(16, 64) → (1024,)`.

- you may be wondering why we're going to all this trouble to do this? reshape this, reshape that? well in this particular case it is because the function `cross_entropy` expects the data to be organized in a "specific" way. hmmm which way, you may ask?

    ![Pytorch Transfomer: forward](images/pytorch-transformer-forward.png)

- well... let's understand what we have so far:

    ```text
    logits   (1024, 65) = 1024 predictions with 65 possible answers each (one score per character)
    targets  (1024,)    = 1024 correct answers, one token id per prediction (e.g. "A" -> 0)
    ```

- so those two tensors are passed to the cross_entropy function and we get our loss...

- we'll leave it here for today. tomorrow we're starting with kv-cache for our transformer, stay around!

### Day 46

- today we continue with chapter 5 of cuda for llms: "transformer inference in cuda".

- when it comes to transformers training and inference have some important differences.

- during training we already have the whole sequence, so we can predict the next token at all positions in parallel!

- so at inference time why do we generate one token at a time? well... we need to know which token we selected before we can predict the one after it.

- now during inference... every time we add a token, do we really need to compute the keys and values for all the previous tokens again? not really...

- that's where the kv-cache comes in... the goal is to avoid recomputing the keys and values of previously processed tokens during autoregressive generation.

    ![Why do we need a kv-cache?](images/why-do-we-need-a-kv-cache.png)

- remember gemm and gemv from day 41? with the kv-cache we only need one query per head for the new token, so we go from multiplying two matrices (gemm) to multiplying the key matrix by a single query vector (gemv). this is easier to see with code... let's say we have 5 tokens cached and we're processing a new token:

    ```python
    # without kv-cache, compute projections for all tokens
    q = x @ W_q  # (6, 128) @ (128, 128)
    k = x @ W_k  # (6, 128) @ (128, 128)
    v = x @ W_v  # (6, 128) @ (128, 128)
    ```

- with kv-cache we only need to do this:

    ```python
    # compute projections for only 1 token
    q = x_new @ W_q  # (1, 128) @ (128, 128)
    k = x_new @ W_k  # (1, 128) @ (128, 128)
    v = x_new @ W_v  # (1, 128) @ (128, 128)
    ```

    ![KV Cache: From GEMM to GEMV](images/kv-cache-gemm-gemv.png)

- with the basics out of the way, let's take a look at the re-implementation of our `PytorchHead` with kv-cache.

    ```python
    class PytorchHead(nn.Module):
        def forward(self, x, kv_cache=None):
            q = self.query(x)
            k = self.key(x)
            v = self.value(x)

            if kv_cache is not None:
                k_cache, v_cache = kv_cache
                k = torch.cat([k_cache, k], dim=1)
                v = torch.cat([v_cache, v], dim=1)

            weights = q @ k.transpose(-2, -1) * (k.size(-1) ** -0.5)
            if kv_cache is None:
                T = x.size(1)
                weights = weights.masked_fill(self.mask[:T, :T] == 0, float("-inf"))

            return weights.softmax(dim=-1) @ v, (k, v)
    ```

- we pass `kv_cache` to the `forward` method so we can keep the cache outside the node.

- here `torch.cat` appends the new key and value to the cache, and `dim=1` makes sure it happens along the token dim., remember `(B, T, head_size)`?

- so let's say our cache so far is `(1, 4, 32)`, with 4 tokens stored, and our new k is `(1, 1, 32)`, then after applying `torch.cat` we get a tensor with dims `(1, 5, 32)`, which now includes the new token...

- the return value of the forward pass is different as well, we're now returning the output along with the updated kv-cache `(k, v)`.

- it's also important to note that our cache grows by one row per generated token.

    ![Head: forward with KV cache](images/pytorch-head-forward-kv-cache.png)

    ```python
    class PytorchMultiHeadAttention(nn.Module):
        def forward(self, x, kv_cache=None):
            outputs = []
            new_cache = []
            for i, head in enumerate(self.heads):
                head_cache = kv_cache[i] if kv_cache is not None else None
                out, cache = head(x, head_cache)
                outputs.append(out)
                new_cache.append(cache)

            return self.proj(torch.cat(outputs, dim=-1)), new_cache
    ```

- since each attention head has its own learned parameters, it also has its own keys and values...

- what does this mean? well, this means we need a kv-cache per head!

- `head_cache = kv_cache[i] if kv_cache is not None else None` as you may expect, this line retrieves the cache for a particular head. that line is a bit "intense", so here is the same line but easier to read:

    ```python
    if kv_cache is not None:
        head_cache = kv_cache[i]
    else:
        head_cache = None
    ```

- `new_cache` also keeps the cache results for each head, and it's important to notice this is not duplicating the tensor data but creating a list with references to those tensors.

- the rest of the code is the same as before, `self.proj` mixes the information from all the heads.

- alright.. we're still not done with the kv-cache implementation, we're still missing the nodes: `PytorchBlock` and `PytorchTransformer`. let's resume tomorrow, stay around!

    ![MultiHeadAttention: forward with KV cache](images/pytorch-multihead-forward-kv-cache.png)

### Day 47

- today we continue with chapter 5 of cuda for llms: "transformer inference in cuda".

- so yesterday we explained the implementations for the nodes `PytorchHead` and `PytorchMultiHeadAttention`, let's complete the implementation.

- first the kv-cache version of the node `PytorchBlock`. feel free to skip the `__init__` method, the only relevant part is the forward pass.


    ```python
    class PytorchBlock(nn.Module):

        def __init__(self, n_embd, n_head):
            super().__init__()
            head_size = n_embd // n_head
            self.attn = PytorchMultiHeadAttention(n_head, head_size)
            self.ff = PytorchFeedForward(n_embd)
            self.ln1 = nn.LayerNorm(n_embd)
            self.ln2 = nn.LayerNorm(n_embd)

        def forward(self, x, kv_cache=None):
            out, new_cache = self.attn(self.ln1(x), kv_cache)
            x = x + out
            return x + self.ff(self.ln2(x)), new_cache
    ```

- the only difference is that now the decoder block passes the `kv_cache` along if it is given.

- also, the new token gets added to the updated kv-cache and returned in the output of the forward pass for later use. simple enough... nothing too crazy here :)

    ![Block: forward with KV cache](images/pytorch-block-forward-kv-cache.png)

- the kv-cache version of the node `PytorchTransformer` is the main act of today. here there is a bit more going on... so let's break it down!

    ```python
    class PytorchTransformer(nn.Module):
        def forward(self, token_ids, kv_cache=None):
            T = token_ids.size(1)
            start = 0
            if kv_cache is not None:
                if T != 1:
                    raise ValueError("decode one token at a time")
                k, _ = kv_cache[0][0]  # first block, first head
                start = k.size(1)

            if start + T > block_size:
                raise ValueError("context window is full")

            positions = torch.arange(start, start + T, device=token_ids.device)
            tok_emb = self.token_embedding_table(token_ids)
            pos_emb = self.position_embedding_table(positions)
            x = tok_emb + pos_emb

            new_cache = []
            for i, block in enumerate(self.blocks):
                block_cache = kv_cache[i] if kv_cache is not None else None
                x, cache = block(x, block_cache)
                new_cache.append(cache)

            logits = self.lm_head(self.ln_f(x))
            return logits, new_cache

        def prefill(self, token_ids):
            return self(token_ids)

        def decode_step(self, token_id, kv_cache):
            return self(token_id, kv_cache)
    ```

    ![Transformer: forward with KV cache](images/pytorch-transformer-forward-with-kv-cache.png)


- so what does `kv_cache[0][0]` return? it helps to write it as `kv_cache[block_index][head_index]` so we can see what each index represents. 

- remember... our transformer has 8 decoder blocks, so `block_index` is a number between `[0, 7]`. each block has 4 attention heads, so `head_index` is a number between `[0, 3]`. 

- in this case, `kv_cache[0][0]` gives us the cached keys and values `(k, v)` for the first head in the first decoder block. 

- we only need the keys here, so we unpack the pair as `k, _`. the `_` is a common convention for saying i don't care about the value of this variable... 

- once we have `k`, we do `start = k.size(1)`. remember... the shape of `k` is `(B, T, head_size)`, so the size of the second dimension tells us how many tokens we already have in the cache. that is our sequence length `T`... which in this case also gives us the position of the next token, for example:

    ```text
    token ids = [10, 4, 12, 7]
    positions = [0, 1, 2, 3]
    tokens in the cache = 4
    start = k.size(1) = 4
    next token position = 4
    ```

- the loop `for i, block in enumerate(self.blocks):` is the same dance as before... 

- we pass each block `x` and its cache, then append the updated cache to `new_cache` and pass the updated `x` to the next block, and so on...

- finally, how do we call all this stuff? 

- notice how we only pass one token to `model.decode_step()`? well, `model.prefill()` already cached the keys and values for the first 4 tokens... so all we have left to process is `token_5`.

    ```python
    prompt_tokens = torch.tensor([[10, 4, 12, 7]], device=device)
    model.eval()
    with torch.inference_mode():
        # prefill: process tokens 1 to 4
        logits, kv_cache = model.prefill(prompt_tokens)
        token_5 = logits[:, -1, :].argmax(dim=-1, keepdim=True)

        # decode: only pass in token 5
        logits, kv_cache = model.decode_step(token_5, kv_cache)
        token_6 = logits[:, -1, :].argmax(dim=-1, keepdim=True)
    ```

- so, in other words prefill runs the whole prompt once and fills our kv-cache, then the decode_step runs one token plus the cache so it grows by one in each call, pretty nice! :)

- let's leave it here for today... tomorrow we will continue with mixture of experts (moe), stay around!

### Day 48

- today we continue with chapter 5 of cuda for llms: "transformer inference in cuda".

- our focus today is on mixture of experts (moe). 

- remember the feed-forward layer in our transformer? with moe we swap that layer out for a bunch of feed-forward networks that can run in parallel. we call them "experts".

- those so called "experts" have the same architecture but different learned weights. 

- it's important to understand that experts specialize during training, through learnable parameters. we don't get to say "you handle the cat memes" :)

    ![Transformer with MoE](images/transformer-moe.png)

- the cool thing about moe is that we can add more experts without having to run all of them for every token.

- take [Qwen3-235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B#model-overview) for example. `235B` means it has 235 billion parameters in total. the `A22B` means only 22 billion are active per token. that is about 9.4% of the whole model!

- ok... now if we read the model card for `Qwen3-235B-A22B` we see that:

    ```text
    Number of Experts: 128
    Number of Activated Experts: 8
    ```

- this means the moe router picks 8 out of 128 experts for each token. so we skip the weights of the other 120 experts, pretty cool, right?

- but wait... 8 out of 128 is ~ 6.25%. where did the 9.4% we calculated come from? 

- so... those 22 billion active parameters include the weights of the selected experts plus the weights we use for every token, like the ones in the attention layers, so if you add those up the math works out...

- so far so good, right? 

- ok... so how do we pick which experts to use for each token?   

- we need to follow the algorithm below, and i'm adding an image so this is easy to follow as well.

- router: a linear layer scores each expert for the token.

- softmax: we turn those scores into probabilities.

- top-k selection: we pick the `k` experts with the highest probabilities.

- renormalize: we rescale those probabilities so the weights add up to 1.

- output combination: we run only the experts we picked and add up their weighted outputs.

    ![MoE Routing](images/moe-routing.png)

- let's leave it here for today. tomorrow we will continue with the moe code implementation, stay around!

### Day 49

- today we continue with chapter 5 of cuda for llms: "transformer inference in cuda".

- so yesterday we saw how moe routing works. now let's focus on the `MoEFeedForward` pytorch implementation.

    ```python
    class MoEFeedForward(nn.Module):

        def __init__(self, n_embd):
            super().__init__()
            self.gate = nn.Linear(n_embd, n_experts, bias=True)
            self.experts = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(n_embd, 4 * n_embd),
                    nn.GELU(),
                    nn.Linear(4 * n_embd, n_embd)
                ) for _ in range(n_experts)
            ])
    ```

- remember the "gate" and the "experts" we talked about yesterday? 

- in the code above, `self.gate` is the linear layer that acts as our gate, and `self.experts` holds the feed-forward networks, one for each expert...

- the gate scores each expert for a given token, and using those scores we decide which top-k experts get that token. the value of k depends on the model configuration.

- for example, in our transformer `k = 2`, but for `Qwen3-235B-A22B`, `k = 8`.

    ![MoE: __init__](images/moe-init.png)

- the `__init__` is not too different from what we've already seen, linear layers and feed-forward layers... the forward pass is a bit more interesting :)

    ```python
    class MoEFeedForward(nn.Module):

        def forward(self, x):
            B, T, C = x.shape
            x_flat = x.view(B * T, C)

            gate_logits = self.gate(x_flat)
            gate_probs = torch.nn.functional.softmax(gate_logits, dim=-1)

            topk_probs, topk_indices = torch.topk(gate_probs, top_k, dim=-1)
            topk_probs = topk_probs / topk_probs.sum(dim=-1, keepdim=True)

            combined = torch.zeros_like(x_flat)

            for i in range(x_flat.shape[0]):
                token_output = torch.zeros(C, device=x_flat.device)
                for j in range(top_k):
                    expert_idx = topk_indices[i, j]
                    expert_prob = topk_probs[i, j]
                    expert_output = self.experts[expert_idx](x_flat[i:i+1])
                    token_output += expert_prob * expert_output.squeeze(0)
                combined[i] = token_output

            return combined.view(B, T, C)
    ```

    ![MoE: forward](images/moe-forward.png)

- the first line that deserves attention: `x_flat = x.view(B * T, C)`

- so why do we flatten `x`? `self.gate` can already handle `(B, T, C)`, but putting each token in its own row makes it easier to loop over all the tokens in the batch. let's see an example...

- before flattening:

    ```text
    sequence 0
        "i"     [0.12, 0.34, ..., 0.56]
        "love"  [0.45, 0.67, ..., 0.89]
        "cats"  [0.23, 0.78, ..., 0.12]

    sequence 1
        "you"   [0.56, 0.34, ..., 0.78]
        "love"  [0.89, 0.12, ..., 0.45]
        "dogs"  [0.34, 0.56, ..., 0.67]
    ```

- after flattening:

    ```text
    row 0    "i"     [0.12, 0.34, ..., 0.56]
    row 1    "love"  [0.45, 0.67, ..., 0.89]
    row 2    "cats"  [0.23, 0.78, ..., 0.12]
    row 3    "you"   [0.56, 0.34, ..., 0.78]
    row 4    "love"  [0.89, 0.12, ..., 0.45]
    row 5    "dogs"  [0.34, 0.56, ..., 0.67]
    ```

- btw... did you notice how "love" has different values in the two sequences? both start with the same embedding, but during self-attention the first "love" picks up information from "i" and the second from "you". so by the time the moe router sees them, their vectors can be different...

- ok so what is next? `gate_logits = self.gate(x_flat)` gives us 8 scores per token, one for each expert. then we call `softmax` with `dim=-1` to turn those scores into probabilities that add up to 1 in each row.

- `topk_probs, topk_indices = torch.topk(gate_probs, top_k, dim=-1)` gives us the 2 highest probabilities per row and the indices of those experts. we then renormalize the 2 probabilities so they add up to 1...

- with this block we iterate through each token, x_flat.shape[0] in our example above is 6. 

    ```python
    for i in range(x_flat.shape[0]):
        token_output = torch.zeros(C, device=x_flat.device)
    ```

- then for the selected experts we combine their "expert" outputs :)

    ```python
    for j in range(top_k):
        # ...
        token_output += expert_prob * expert_output.squeeze(0)
    ```

- alright, we covered the most important points. tomorrow we are going back to the cuda side of things... stay around!

### Day 50

- today we started chapter 6 of cuda for llms: "optimizing our transformer kernels".

- before we go on any optimization "adventure", it makes sense to take a step back and establish a baseline...

- why? well... say you test your super-duper optimized kernel and it takes 10 microseconds to run.

- so, did we actually make it faster?

- hmm... did it take 20 microseconds before, or 5? see what i mean? we need a reference point, and that is our baseline.

- nvidia provides two primary profiling tools: nsight compute (ncu) and nsight systems (nsys).

    ![Profiling CUDA kernels](images/profiling-cuda-kernels.png)

- remember our "imaginary" kernel that took 10 microseconds to run? 

- with nsight compute (ncu) we can take a closer look at that kernel and check things like occupancy, memory throughput, compute utilization and register pressure, etc.

- cool... but what if we want to know what happens in between kernel launches? 

- for that we have nsight systems (nsys). it gives us a timeline of the whole application. 

- we can see the order in which we launch the kernels, which cuda streams they run on, and when the cpu has to wait for the gpu.

- the following `ncu` command generates a detailed report that we can use for profiling our kernels:

    ```shell
    ncu --set full -o output_profile ./your_program
    ```

- i will leave it here for today. tomorrow we will start going through the cuda optimizations one by one. first on the list: gemv. stay around!

### Day 51

- today we continue with chapter 6 of cuda for llms: "optimizing our transformer kernels".

- my plan was to focus on cuda for today but then decided to enter the arithmetic intensity rabbit hole, bear with me... :)

- remember gemm from day 41? we multiply two matrices. with gemv we multiply a matrix by a vector.

- gemm and gemv might be cousins... but why are their workloads different on the gpu?

- when something is not super intuitive, do the math...

- ok... so meet our new best friend, arithmetic intensity. it answers one simple question... how many floating point operations (flops) do we get for each byte we move?

    ```text
    arithmetic intensity = flops / bytes transferred
    ```

- btw... did you notice that "ai" is short for arithmetic intensity, no way that is an accident! :)

- so first we'll count the flops for gemv and gemm. then we'll count how many bytes each one reads and writes (bytes transferred).

- let's take an `m x n` matrix `A` and a vector `x`.

    ```text
       A         x
    [ 1  2 ]   [ 1 ]
    [ 3  4 ]   [ 2 ]
    ```

- so what are all the multiplications and additions we need to do?

    ```text
    row 0:  (1 * 1) + (2 * 2) = 1 + 4 = 5
    row 1:  (3 * 1) + (4 * 2) = 3 + 8 = 11
    ```

- so if we count all the multiplications and additions, we get...

    ```text
    row 0:  2 multiplications + 1 addition  = 3 flops
    row 1:  2 multiplications + 1 addition  = 3 flops

    total:  4 multiplications + 2 additions = 6 flops
    ```

- see the pattern? each row requires `n` multiplications and `n - 1` additions...

- so we can generalize, if we have `m` rows our total number of floating point operations is: 

    ```text
    m * (n + n - 1)
    mn + mn - m
    flops = 2mn - m
    ```

- now let's do the same for gemm with two `2 x 2` matrices.

    ```text
       A          B            C
    [ 1  2 ]   [ 1  3 ]   [  5  11 ]
    [ 3  4 ]   [ 2  4 ]   [ 11  25 ]
    ```

- each of the 4 elements in `C` takes 2 multiplications and 1 addition. that's `4 * (2 + 1) = 12` flops.

- so if `A` is `m x k` and `B` is `k x n`, we have `m * n` elements in `C`. each one takes `k` multiplications and `k - 1` additions.

    ```text
    m * n * (k + k - 1)
    mnk + mnk - mn
    flops = 2mnk - mn
    ```

- so what do we have so far? `2mn - m` flops for gemv and `2mnk - mn` flops for gemm.

- ok... how many bytes do we transfer for gemv? we're using fp32, so each value takes 4 bytes.

- let's say `m = n`. we read the matrix and the vector once and write the result once.

    ```text
    read  A (n x n) = 4n^2 bytes
    read  x (n x 1) = 4n bytes
    write y (n x 1) = 4n bytes

    total = 4n^2 + 4n + 4n = 4n^2 + 8n bytes
    ```

- so what's the arithmetic intensity for gemv? for large `n`, the `n^2` terms dominate...

    ```text
    arithmetic intensity = (2n^2 - n) / (4n^2 + 8n)
                         ~ 2n^2 / 4n^2
                         = 0.5 flops/byte
    ```

- and for gemm? let's say `m = n = k`. we read `A` and `B` once and write `C` once.

    ```text
    read  A (n x n) = 4n^2 bytes
    read  B (n x n) = 4n^2 bytes
    write C (n x n) = 4n^2 bytes

    total = 4n^2 + 4n^2 + 4n^2 = 12n^2 bytes
    ```

- so for large `n` we get...

    ```text
    arithmetic intensity = (2n^3 - n^2) / 12n^2
                         ~ 2n^3 / 12n^2
                         = n/6 flops/byte
    ```

- so what do we have so far? the arithmetic intensity is...

    ```text
    gemv ~ 0.5 flops/byte
    gemm ~ n/6 flops/byte
    ```

- ok... but what does that mean for gemv? for every 4 bytes we load from `A`, we do about `0.5 flops/byte * 4 bytes = 2 flops`.

- now let's start with `n = 768` and keep doubling it. what happens?

    ```text
    arithmetic intensity (flops/byte)

    n = 768  | gemv 0.5 | gemm 128
    n = 1536 | gemv 0.5 | gemm 256
    n = 3072 | gemv 0.5 | gemm 512
    n = 6144 | gemv 0.5 | gemm 1024
    ```

- see the pattern? gemv stays at about `0.5` flops/byte, but the arithmetic intensity for gemm doubles every time...

- with gemv, the gpu usually spends more time moving data than doing the math. that is why gemv is memory bound.

- with gemm we reuse the same values over and over, so for big enough matrices the math itself becomes the bottleneck. that is why gemm is compute bound.

- so would faster math help both kernels equally? not really. it speeds up a compute-bound gemm, but gemv barely cares, since we're already waiting on memory.

    ![Arithmetic Intensity: GEMV vs GEMM](images/ai-gemv-vs-gemm.png)

### Day 52

- today we continue with chapter 6 of cuda for llms: "optimizing our transformer kernels".

- let's start with a [naive implementation of gemv](books/cuda_llms/6_optim/gemv/1_naive.cu) in cuda. one thread per row...

    ```c
    __global__ void gemv(float* A, float* x, float* y, int M, int N) {
        int row = blockIdx.x * blockDim.x + threadIdx.x;
        if (row < M) {
            float sum = 0.0f;
            for (int col = 0; col < N; ++col) {
                sum += A[row * N + col] * x[col];
            }
            y[row] = sum;
        }
    }
    ```

- nothing special here, each thread computes the dot product of its row and `x` and stores it in `y[row]`. that's it!

- so what's the issue with this solution then?

- the issue is the memory access pattern... let's take a closer look at the part that reads matrix A: `A[row * N + col]`

    ![GEMV: Why columns reads are slow?](images/gemv-why-columns-reads-are-slow.png)

- notice the `row * N` part? let's say `N = 8192`. what does each thread read when `col = 0`?

    ```text
    offsets from the start of A

    thread 0 -> A[0]     (+0 bytes)
    thread 1 -> A[8192]  (+32,768 bytes)
    thread 2 -> A[16384] (+65,536 bytes)
    thread 3 -> A[24576] (+98,304 bytes)
    ```

- see the jump? consecutive threads read values `8192` floats apart. with fp32, that's `8192 * 4 = 32,768` bytes apart.

- you might be wondering... what's the issue with jumping around? 

- well... there's this thing called "memory coalescing". the gpu tries to combine memory accesses from threads in a warp into as few transactions as possible.

- so... the gpu accesses global memory in aligned chunks of 32 bytes. hold onto this for a moment, we'll be back...

- just in case you didn't know... cuda groups threads into warps. think of a warp as a cult of threads, they're always in groups of 32, and they only like to hang out with their neighbors :)

    ```text
    warp 0 - threads [0-31]
    warp 1 - threads [32-63]
    warp 2 - threads [64-95]
    ```

- so why bring up warps? that's where memory coalescing happens.

- let's say all 32 threads read one float each, side by side in memory. if the first float starts on a 32-byte boundary, the gpu can serve the whole warp in just 4 memory transactions.

- why 4? remember those 32-byte chunks?

    ```text
    1 fp32 float = 4 bytes
    1 transaction = 32 bytes = 8 floats

    transaction 1 -> threads 0-7
    transaction 2 -> threads 8-15
    transaction 3 -> threads 16-23
    transaction 4 -> threads 24-31

    32 floats / 8 floats per transaction = 4 transactions
    ```

    ![Cache lines](images/cache-lines.png)

- remember that jump of `8192` floats? those reads are uncoalesced. we might need 32 transactions just to use one float from each chunk, not nice... :(

- so how do we fix this? will our 32 threads finally get to hang out with their neighbors? 

- tune in tomorrow for the next episode :)

### Day 53

- today we continue with chapter 6 of cuda for llms: "optimizing our transformer kernels".

- yesterday we explained the issue with the naive gemv implementation. today we'll fix it with coalesced memory access.

- here is the code for the [coalesced version](books/cuda_llms/6_optim/gemv/2_coalesced_warp.cu):

    ```c
    __global__ void gemv(float* A, float* x, float* y, int M, int N) {
        assert(blockDim.x == warpSize);

        int row = blockIdx.x;
        if (row >= M) {
            return;
        }
        
        int tid = threadIdx.x;
        float partial_sum = 0.0f;
        for (int col = tid; col < N; col += blockDim.x) {
            partial_sum += A[row * N + col] * x[col];
        }

        float sum = warp_reduce_sum(partial_sum);
        if (tid == 0) {
            y[row] = sum;
        }
    }
    ```

- so what changed? in the naive version, one thread processed an entire row of `A` to compute `y[row]`, and the downside is that threads end up reading from memory locations that are far apart, which leads to wasted transactions.

- for the coalesced version, we have a block of 32 threads, exactly one warp, working together on that same row to compute a single output element.

- there are a few things to note. first, we iterate over the cols while `col < N`.

- each thread starts at its own thread id column (tid), then all 32 threads start jumping like rabbits... with a stride of 32 columns in each iteration...

- why are we doing this sort of weird setup? well... if you notice, each thread has a different starting point, their own thread id, and since they jump by the same constant amount, they won't overlap!

- this is great because they can work on their own without touching the intermediate results of other threads, and once we're done we just need to combine their results... more on that in a minute.

- so here's what is actually happening. in this example, we have two blocks, one per row, with 64 cols each. the important thing to notice is that we're working in individual blocks. thread 0 of block 0 is a different thread from thread 0 of block 1, so each block has its own set of 32 partial sums. this is really important.

    ```text
    block 0 -> row 0 -> y[0]

    step 0 (columns 0-31)
    thread 0 -> partial_sum += A[0] * x[0]
    thread 1 -> partial_sum += A[1] * x[1]
    thread 2 -> partial_sum += A[2] * x[2]
    thread 3 -> partial_sum += A[3] * x[3]

    step 1 (columns 32-63)
    thread 0 -> partial_sum += A[32] * x[32]
    thread 1 -> partial_sum += A[33] * x[33]
    thread 2 -> partial_sum += A[34] * x[34]
    thread 3 -> partial_sum += A[35] * x[35]

    block 1 -> row 1 -> y[1]

    step 0 (columns 0-31)
    thread 0 -> partial_sum += A[64] * x[0]
    thread 1 -> partial_sum += A[65] * x[1]
    thread 2 -> partial_sum += A[66] * x[2]
    thread 3 -> partial_sum += A[67] * x[3]

    step 1 (columns 32-63)
    thread 0 -> partial_sum += A[96] * x[32]
    thread 1 -> partial_sum += A[97] * x[33]
    thread 2 -> partial_sum += A[98] * x[34]
    thread 3 -> partial_sum += A[99] * x[35]
    ```

- i want you to pay attention to the sequence of threads and where they land. for example, at step 0, threads 0, 1, 2, and 3 read neighboring columns, this is good... coalescing!

- ok... now we have 32 partial sums per row for each block. how do we combine them into a single value for `y[row]`? for that we use warp level sum reduction. 

    ![GEMV: coalesced](images/gemv-coalesced.png)

- here is the spell :)

    ```c
    __device__ __forceinline__ float warp_reduce_sum(float val) {
        for (int offset = warpSize / 2; offset > 0; offset /= 2) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        return val;
    }
    ```

- i have to confess, the first time i saw this code i was like... what the hell? haha. to make your life a bit easier, have a look at the image below. 

- `__shfl_down_sync` lets threads in the same warp share values through registers. in our gemv example, thread 0 starts by adding the partial sum from thread 16 to its own value...

    ![Warp-level sum reduction](images/warp-level-sum-reduction.png)

- once you've summed all the partial sums with our shuffle, the answer for the row (for that block) will be stored in the final sum of lane 0. 

- that's because of how we use `__shfl_down_sync` together with `+=`. see the image again.

- let's leave it here for today. tomorrow we'll profile both solutions to understand a bit more about what's going on...

### Day 54

- today we continue with chapter 6 of cuda for llms: "optimizing our transformer kernels".

- let's pick up where we left off yesterday and profile both gemv kernels, the naive one and the coalesced one.

- i profiled both kernels on my rtx 5090 using a setup similar to the one in the book, with the same input size (`M = 16384`, `N = 8192`).

- here's the `ncu` command i used:

    ```shell
    ncu --set full \
        --section SpeedOfLight_HierarchicalDoubleRooflineChart \
        --section MemoryWorkloadAnalysis \
        --section Occupancy \
        --kernel-name gemv \
        --page details --print-summary per-kernel \
        --export profiles/1_naive.ncu-rep --force-overwrite \
        profiles/1_naive
    ```

- these are the results for both kernels.

    ```text
    --- Naive GEMV (uncoalesced) ---
    Duration                     0.912 ms
    DRAM Throughput               33.7 %
    L1/TEX Cache Throughput       99.5 %
    Compute (SM) Throughput        4.5 %
    Achieved Occupancy            16.7 %

    --- Coalesced Warp GEMV ---
    Duration                     0.469 ms  (1.95x speedup)
    DRAM Throughput               65.3 %
    L1/TEX Cache Throughput       10.5 %
    Compute (SM) Throughput        8.9 %
    Achieved Occupancy            47.3 %
    ```

- so let's break this down! 

- what is `l1/tex`? l1 here stands for level 1 cache on the gpu. its job is to keep recently used data close to the threads. this also happens to handle texture data, thus the tex.

- the book makes an excellent observation about `l1/tex`, note the naive kernel hit `99.5%` `l1/tex throughput`. sounds great, right? 

- well... a busy pipeline doesn't mean we're using it efficiently.

- remember those uncoalesced reads from day 52? for the naive version we ended up doing a lot of wasted transactions, the warps are not taking full advantage of the cache lines, using a small fraction of each.

- dram throughput tells us how much of the available memory bandwidth we're using, "useful bandwidth", so you'll notice that this percentage is much lower in the naive version. that's because the memory transactions are less full and poorly utilized. 

- on the contrary, for the coalesced version, this number is much higher because of the coalescing, since each memory transaction is fuller...

- this brings us to an extremely important profiling lesson to keep in mind, as the book puts it "high utilization of one unit, does not mean good performance"

- finally, i tried increasing the number of threads per block from `256` to `1024` and the naive kernel got slower... 

- that got me thinking hmm why? the book uses 1024 threads per block, so the naive version looks much worse than the coalesced one in their example, note that with 1024 threads it took 3.85 ms, and with 256 only 0.91 ms:

    ```text
    --- Naive GEMV (uncoalesced) ---
    Duration                     3.855 ms
    DRAM Throughput                8.0 %
    L1/TEX Cache Throughput       93.8 %
    Compute (SM) Throughput        1.1 %
    Achieved Occupancy            65.8 %
    ```

- so what changed? remember we have one thread per row in the naive version...

    ```text
    16384 rows / 256 threads per block  = 64 blocks
    16384 rows / 1024 threads per block = 16 blocks
    ```

- why was it faster with 256 threads per block? my 5090 has ~170 sms, and with 64 blocks instead of 16 we can spread the work across more of them.

- so... can we keep going? what if we drop to `128` threads per block? that gives us `16384 / 128 = 128` blocks, enough to keep up to 128 sms busy...

- now the naive kernel is down to `0.544 ms`, pretty close to the `0.469 ms` we got with the coalesced version using 32 threads per block.

    ```text
    --- Naive GEMV (uncoalesced) ---
    Duration                     0.544 ms
    DRAM Throughput               56.3 %
    L1/TEX Cache Throughput       88.1 %
    Compute (SM) Throughput        7.6 %
    Achieved Occupancy             8.3 %
    ```

- this is a good place to stop for today, i wanted to make it really clear how important it is to have more blocks doing work. tomorrow we'll continue with an improvement for gemv addressing that block limitation of our current solution so far.

    ![Profiling GEMV: Naive vs. Coalesced](images/profiling-gemv-naive-vs-coalesced.png)

### Day 55

- today we continue with chapter 6 of cuda for llms: "optimizing our transformer kernels".

- yesterday we saw that increasing the number of blocks can help increase the amount of work the gpu can do in parallel.

- so far, our coalesced code keeps the number of threads per block at just 32 threads (a single warp).

- that's no accident: in cuda, warps are "special", and threads within the same warp can communicate really easily with each other through registers using warp shuffle instructions.

- if we want to increase the number of threads per block (128, 256, etc.), we need to find a way to reduce values across multiple warps within the same block.

- ok... so let's have a look at the [code using more than one warp](books/cuda_llms/6_optim/gemv/3_coalesced_warpblock.cu) (32+ threads).

    ```c
    __global__ void gemv(float* A, float* x, float* y, int M, int N) {
        int row = blockIdx.x;
        if (row >= M) {
            return;
        }
        
        int tid = threadIdx.x;
        float partial_sum = 0.0f;
        for (int col = tid; col < N; col += blockDim.x) {
            partial_sum += A[row * N + col] * x[col];
        }

        float sum = block_reduce_sum(partial_sum);
        if (tid == 0) {
            y[row] = sum;
        }
    }
    ```

- if you look at this code, it looks exactly the same as the gemv version we saw before, but now we call a different method... `block_reduce_sum`.

- since now we're using more than 32 threads, we can't simply call `warp_reduce_sum`... instead, we need to use a new function: `block_reduce_sum`.

- now... let's try to understand `block_reduce_sum`. i didn't use the function from the book, because i think my version is more beginner friendly:

    ```c
    __device__ __forceinline__ float block_reduce_sum(float val) {
        __shared__ float warp_sums[32];
        const int lane      = threadIdx.x % warpSize;
        const int warp_id   = threadIdx.x / warpSize;
        const int num_warps = blockDim.x / warpSize;

        val = warp_reduce_sum(val);
        if (lane == 0) {
            warp_sums[warp_id] = val;
        }
        __syncthreads();

        if (warp_id == 0) {
            val = (lane < num_warps) ? warp_sums[lane] : 0.0f;
            val = warp_reduce_sum(val);
        }
        return val;
    }
    ```

- `__shared__ float warp_sums[32];` the first line allocates shared memory for the partial sums of each warp.

- you might be wondering why we're so confident that we only need 32 slots?

- well, a block can have a maximum of 1024 threads, so `1024 / 32 = 32`. this means that unless nvidia increases the block size, we're good with this size.

- the next three lines define some convenient variables we need: `lane`, `warp_id`, and `num_warps`. here's the thinking behind each one, just to build some intuition:

- for `lane`, we use modulo, because each lane is a number between 0 and 31, but thread ids in the block can go up to 1023. so if we take `tid % warpSize` we get the lane.

- `warp_id` is easy. if you do integer division by `warpSize`, you end up with the warp identifier.

- for example, `tid = 60`, so `60 / 32 = 1`, which means we're in warp 1, the second warp (remember, it's 0-based).

- for `num_warps`, we take the total number of threads in the block (blockDim.x) and divide it by the number of threads per warp. that gives us how many warps are in the block.

- now we do the same as before. we reduce at the warp level with `val = warp_reduce_sum(val);`. remember, now we have more than one warp, so we get multiple partial sums.

- as before, each warp's answer lives in lane 0, the first lane, which is why we only take that value and store it in `warp_sums[warp_id] = val;`

- `__syncthreads();` this part is really important.

- all the warps need to stop here and wait until every other warp has finished its sum and stored it in shared memory, otherwise we could end up with a race condition...

- now that we have a partial sum for each warp, it's time to get our final answer for the row. remember, all we're doing is splitting the work for one row across multiple threads.

- and since we have more than 32 threads, we have to reduce across multiple warps too. so yeah, all this dance is just because of that...

- `if (warp_id == 0)` means only the first warp does the final reduction.

- with 128 threads, we have 4 warps, so lanes 0 to 3 each read one sum from `warp_sums` and the rest use `0.0f`.

- `warp_reduce_sum` adds them up, and thread 0 writes the result to `y[row]`.

    ![Block-level sum reduction](images/block-level-sum-reduction.png)

- let's leave it here for today. tomorrow we'll look at a vectorized version of gemv. stay around!

### Day 56

- today we continue with chapter 6 of cuda for llms: "optimizing our transformer kernels".

- vectorization is a topic we've seen a lot in my 100 days cuda series. the idea is pretty simple... instead of loading from memory one value at a time, you load more at once, in this case 4 values at a time.

- so what do we gain here? well, loading 4 floats one at a time takes 4 load instructions. with `float4`, we can load all 4 in one go. that's 3 fewer instructions...

- ok... so let's have a look at the [gemv implementation](books/cuda_llms/6_optim/gemv/4_vectorized.cu) this time with vectorization:

    ```c
    __global__ void gemv(float* A, float* x, float* y, int M, int N) {
        int row = blockIdx.x;
        if (row >= M) {
            return;
        }
        
        int tid = threadIdx.x;
        const int n4 = N / 4;
        float4* A4 = reinterpret_cast<float4*>(A + row * N);
        float4* x4 = reinterpret_cast<float4*>(x);

        float partial_sum = 0.0f;
        for (int col = tid; col < n4; col += blockDim.x) {
            float4 a = A4[col];
            float4 b = x4[col];
            partial_sum += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }

        float sum = block_reduce_sum(partial_sum);
        if (tid == 0) {
            y[row] = sum;
        }
    }
    ```

- so what's going on here with `reinterpret_cast<float4*>(...)`?

- let's take `x` and `x4` as an example. you can think of `x4` as a different view of x, but one that loads groups of 4 floats at a time.

- it's important to note that x4 points to the same memory as x, so there are no copy operations here... it's just a "reinterpretation" of the data as something different!

- same idea with `A4`... here each row has `N` floats, so `A + row * N` points to the start of the row we want. `A4[0]` gives us the first 4 floats in that row.

- one small detail... this implementation assumes `N` is a multiple of 4. otherwise we'd miss the leftover values and some rows could end up misaligned.

- once we load our 4 floats `float4 a = A4[col];` we can read each value individually like this: `a.x`, `a.y`, `a.z` and `a.w`.

- note that we're still doing 4 individual multiplications... we're vectorizing the loads only, not the math.

    ![GEMV: vectorization with float4](images/gemv-vectorization-float4.png)

- finally, cuda comes with built-in vector types like `float2` and `float4`. each type has a nice `make_<type>` function.

- so... if you already have 4 floats, you can pack them into a `float4` with `make_float4(a, b, c, d)`.

- alright... let's leave it here for today. tomorrow i'd like to profile all the gemv solutions so far and share some observations, stay around!

### Day 57

- today we continue with chapter 6 of cuda for llms: "optimizing our transformer kernels".

- remember on day 51, we went through the arithmetic intensity math and we showed that gemv is memory bound.

- so... if we know our kernel is memory bound, one important metric is dram throughput.

- dram throughput measures how fast data moves between vram and the gpu chip. this includes both directions: how fast we read from vram to the chip, and also how fast we write from the chip to vram. our gemv example is dominated mostly by reads.

- note that we say "vram" to gpu chip. we didn't say cpu to gpu. the transfer from cpu to gpu memory, which normally goes through pcie, is omitted in this measurement, so those cudaMemcpy calls are not included...

    ![CUDA Memory Bandwidth](images/cuda-memory-bandwidth.png)

- oh in case you're wondering, the "d" in dram stands for "dynamic". it gets this name because each bit is stored as a charge in a tiny capacitor, which leaks... so the memory has to be constantly refreshed ("dynamic") to keep its data.

- ok... so we did four solutions for gemv in this series so far. today i included cublas as well, so we have a baseline of what sort of time we should expect for a highly optimized kernel of this sort...

- here are the times for dram throughput:

    ![GEMV comparison](images/gemv-kernel-comparison.png)


    ```text
    kernel     : dram throughput → duration

    naive      : 58.2% → 0.534 ms
    warp       : 64.9% → 0.476 ms
    warp-block : 81.0% → 0.381 ms
    vectorized : 89.2% → 0.344 ms
    cublas     : 89.5% → 0.340 ms
    ```

- so let's do some math to set the stage, and understand this bandwidth thing :)

- the matrix dim. we chose for testing was 16384 x 8192, and since each float takes 4 bytes, we have 16384 x 8192 x 4 ~ 537 mb of matrix data to transfer.

- for the [cublas solution](books/cuda_llms/6_optim/gemv/0_cublas.cu) it took 0.340 ms to transfer 537 mb of matrix data, so this is 537 mb / 0.340 ms ~ 1.58 TB/s of memory bandwidth, which is around 1.58 / 1.792 ~ 88% of peak bandwidth for my rtx 5090.

- in other words, after all this cuda we did, we are stuck at 90% of our gpu's peak memory bandwidth. not just us... but the cublas guys as well :)

- note our fastest solution, the vectorized one, was not too far behind the cublas one, with only around 0.004 ms (4 µs) of difference. not a significant difference...

- after seeing these numbers we can reflect on what memory bound really means... 

- when your program is memory bound, the limit is how fast the data arrives... not how fast the gpu can do math... print that and read it everyday. this means making our math faster here won't help much!

- all these kernels read the same matrix, the faster one is the one keeping that dram throughput the busiest.

- what would it take to go faster from here? well... what if we read fewer bytes? for example, storing the matrix in fp16 instead of fp32 would cut its size in half. if we can keep the same bandwidth, we could get close to half the execution time... now you can see why lower precision and quantization help so much in inference :)

- alright... let's leave it here for today. tomorrow we'll continue with softmax. stay around!

### Day 58

- today we continue with chapter 6 of cuda for llms: "optimizing our transformer kernels".

- we're done with gemv... let's now shift to another fundamental operation, [softmax](books/cuda_llms/6_optim/softmax/).

- this is not the first time i've written about softmax. in my cuda series on day 86 i implemented 5 different variants of softmax. i am leaving the link here for your reference: https://github.com/pavelsimo/100-days-of-cuda#day-86

- so why revisit this topic again? at the time i just gave a short overview of what i did. this time i would like to take the time to explain a bit more...

- as usual we start with the [naive softmax implementation](books/cuda_llms/6_optim/softmax/1_naive.cu):

    ```c
    __global__ void softmax(float* logits, float* probs, int M, int N) {
        int row = blockIdx.x * blockDim.x + threadIdx.x;

        if (row < M) {

            float max_val = -INFINITY;
            for (int col = 0; col < N; ++col) {
                max_val = max(max_val, logits[row * N + col]);
            }

            float sum = 0.0f;
            for (int col = 0; col < N; ++col) {
                sum += expf(logits[row * N + col] - max_val);
            }

            for (int col = 0; col < N; ++col) {
                probs[row * N + col] = expf(logits[row * N + col] - max_val) / sum;
            }
        }
    }
    ```

- if you look at the softmax formula, this implementation is pretty much the same but with one adjusment the numerical stability part.

- we covered this on [day 31](#day-31), but here's a quick reminder... if `x > ~88` and `x` is an fp32 value, the result of `expf(x)` will overflow. that's why we subtract the row max from each logit. if it helps you remember this threshold, 88 is a lucky number in chinese culture :)

- as the book correctly pointed out, this implementation is extremely inefficient. we're reading each logit three times: `logits[row * N + col]`... so can we do better?

- there is this clever mathematical trick we can use to eliminate one of the loops, so we can compute both the max of the logits and the denominator sum in a single loop. 

- this algorithm is called [online softmax](books/cuda_llms/6_optim/softmax/2_online.cu), here is the code:

    ```c
    __global__ void softmax(float* logits, float* probs, int M, int N) {
        int row = blockIdx.x * blockDim.x + threadIdx.x;

        if (row < M) {
            float max_val = -INFINITY;
            float sum = 0.0f;
            for (int col = 0; col < N; ++col) {
                int i = row * N + col;
                float val = logits[i];
                if (val > max_val) {
                    sum = sum * expf(max_val - val);
                    max_val = val;
                }
                sum += expf(val - max_val);
            }

            for (int col = 0; col < N; ++col) {
                int i = row * N + col;
                probs[i] = expf(logits[i] - max_val) / sum;
            }
        }
    }
    ```

- this takes advantage of a property of exponentials: 

    ```text
    e^a x e^b = e^(a + b)
    ```

- every time we get a new `max` value we multiply our running sum by a correction factor of `e^(old_max - new_max)`.

- in that code, the most confusing part is clearly the scale factor, so let's develop some intuition... 

- hmmm but why can we correct the entire sum with a single multiplication? magic? well... every time our max increases, all the previous exponents decrease by exactly the same amount. and thanks to the property above, we can factor out that difference as `e^(old_max - new_max)`.

- sounds good, right? let me show you the math to clear things up...

- ok, let's first start with the base case, where the `max` value does not change, in that case we have:

    ```text
        e^(old_max - new_max)
        e^(max - max)
        e^(0)
        = 1
    ```

- the `1` means there is no correction to the sum so far... note that in the code we simply skip the `if` block in this case... no point multiplying by 1, right?

- ok, now let's say we find a new `max` while iterating over our logits. we know that `old_max - new_max` must be less than 0, for example:

    ```text
        old_max = 2
        new_max = 3

        e^(2 - 3)
        e^(-1)
        ~ 0.37
    ```

- note that since we're getting negative numbers in the exponent, our correction factor is smaller than 1, so we shrink our previous sum to account for the bigger max value that just appeared, exactly what we wanted...

- let's leave it here for today. tomorrow we'll continue with more softmax optimizations. stay around!

    ![Online Softmax](images/online-softmax.png)

### Day 59

- today we continue with chapter 6 of cuda for llms: "optimizing our transformer kernels".

- yesterday we saw online softmax. as you might recall the solution was super naive...

- one single thread was pretty much in charge of a whole row... so tons of room for improvement.

- now let's make it better... we will use a technique we learned with gemv to split the row work across multiple threads.

- since the code is a bit long this time, i will split it into a few blocks so it is easier to understand.

- first code block:

    ```c
    __global__ void softmax(float* logits, float* probs, int M, int N) {
        __shared__ float smem[1024];
        int row = blockIdx.x;
        int tid = threadIdx.x;
        if (row >= M) {
            return;
        }

        float *logits_row = logits + row * N;
        float *probs_row = probs + row * N;
        float thread_max = -INFINITY;
        float thread_sum = 0.0f;
        for (int i = tid; i < N; i += blockDim.x) {
            float val = logits_row[i];
            if (val > thread_max) {
                thread_sum = thread_sum * expf(thread_max - val);
                thread_max = val;
            }
            thread_sum += expf(val - thread_max);
        }

        smem[tid] = thread_max;
        __syncthreads();
        
        // ...
    ```

- `__shared__ float smem[1024];` here we declare the shared memory we're going to use to save the intermediate states needed to calculate [softmax](books/cuda_llms/6_optim/softmax/) for each of our threads.

- the first thing to note is that our matrix rows are now given by blocks, not by threads: `int row = blockIdx.x;`. this is preparation for splitting the work of a row across the threads.

- `float *logits_row = logits + row * N;` then we do some pointer arithmetic to make sure our input and data are easily accessible... this is a common trick, that makes the code afterwards much easier to write and read.

- remember this loop? `for (int i = tid; i < N; i += blockDim.x) ...` each thread starts at `tid` and jumps as rabbit by `blockDim.x` elements on each loop pass, for example, let's say we have 256 threads per block:

    ```text
    thread 0 reads elements 0, 256, 512...
    thread 1 reads elements 1, 257, 513...
    thread 2 reads elements 2, 258, 514...
    ```

- see what happens on each pass? consecutive threads are reading consecutive elements... 

    ```text
        (t0,  t1,  t2)
        (0,   1,   2)
        (256, 257, 258)
        (512, 513, 514)
    ```

- which is why the reads stay coalesced within each warp... cool, right?

- so why `__syncthreads();`? we can't find the max for the whole row until every thread has written their own `thread_max` to shared memory.

- now the second code block:

    ```c
        // ...
        
        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (tid < stride) {
                smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
            }
            __syncthreads();
        }

        float row_max = smem[0];
        __syncthreads();

        smem[tid] = thread_sum * expf(thread_max - row_max);
        __syncthreads();

        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (tid < stride) {
                smem[tid] += smem[tid + stride];
            }
            __syncthreads();
        }

        float row_sum = smem[0];
        __syncthreads();
        for (int i = tid; i < N; i += blockDim.x) {
            probs_row[i] = expf(logits_row[i] - row_max) / row_sum;
        }
    }
    ```

- there is a lot here, but actually only one part deserves explanation, which part?

- yep, you guessed it... the stride loop! this is performing a "reduction". 

- in parallel programming that means you have a bunch of values and you want to put them together as a single value, using "some" operation. so from many to one...

- by "some" operation we mean is usually problem specific, typically max, min, addition...

- so what this thing: `for (int stride = blockDim.x / 2; stride > 0; stride /= 2) { ... }`? that my friend is doing is a hierarchical reduction, fancy... right?

- i could explain it with words, but it is easier if you have a look at the two images below. whoever says an image is worth a thousand words is a wise man...

    ![Reduction: part 1](images/reduction-max-part-1.png)

    ![Reduction: part 2](images/reduction-max-part-2.png)

- alright... let's leave it here for today. tomorrow we'll pick up where we left off with softmax. stay around!

### Day 60

- today we continue with chapter 6 of cuda for llms: "optimizing our transformer kernels".

- if you remember the code from yesterday, we used shared memory and `__syncthreads()` to calculate intermediate values for each thread. 

- for the most part this is ok... during our gemv adventures we learned that we can use warp shuffles to reduce calls to `__syncthreads()` and improve performance.

- the next solution does that:

    ```c
    __global__ void softmax(float* logits, float* probs, int M, int N) {
        int row = blockIdx.x;
        int tid = threadIdx.x;
        if (row >= M) {
            return;
        }

        float *logits_row = logits + row * N;
        float *probs_row = probs + row * N;
        float thread_max = -INFINITY;
        float thread_sum = 0.0f;
        for (int i = tid; i < N; i += blockDim.x) {
            float val = logits_row[i];
            if (val > thread_max) {
                thread_sum = thread_sum * expf(thread_max - val);
                thread_max = val;
            }
            thread_sum += expf(val - thread_max);
        }

        float row_max = block_reduce_max(thread_max);
        float row_sum = block_reduce_sum(thread_sum * expf(thread_max - row_max));
        for (int i = tid; i < N; i += blockDim.x) {
            probs_row[i] = expf(logits_row[i] - row_max) / row_sum;
        }
    }
    ```

- here we use `block_reduce_max` to find `row_max` and `block_reduce_sum` to find `row_sum` (or the normalization factor).

- we implemented `block_reduce_sum` on day 55, and `block_reduce_max` is pretty similar. if you're up for a challenge, try implementing it before checking the code in the repo below.

- we can improve the previous solution by vectorizing the loads, just like we did for gemv on day 56:

    ```c
    __global__ void softmax(float* logits, float* probs, int M, int N) {
        int row = blockIdx.x;
        int tid = threadIdx.x;
        if (row >= M) {
            return;
        }

        const int N4 = N / 4;
        float thread_max = -INFINITY;
        float thread_sum = 0.0f;
        float4 *logits_vec = reinterpret_cast<float4*>(logits + row * N);
        float4 *probs_vec = reinterpret_cast<float4*>(probs + row * N);
        for (int i = tid; i < N4; i += blockDim.x) {
            float4 val = logits_vec[i];
            float vec_max = fmaxf(fmaxf(val.x, val.y), fmaxf(val.z, val.w));
            if (vec_max > thread_max) {
                thread_sum *= expf(thread_max - vec_max);
                thread_max = vec_max;
            }
            thread_sum += expf(val.x - thread_max);
            thread_sum += expf(val.y - thread_max);
            thread_sum += expf(val.z - thread_max);
            thread_sum += expf(val.w - thread_max);
        }

        float row_max = block_reduce_max(thread_max);
        float row_sum = block_reduce_sum(thread_sum * expf(thread_max - row_max));
        for (int i = tid; i < N4; i += blockDim.x) {
            float4 val = logits_vec[i];
            float4 res;
            res.x = expf(val.x - row_max) / row_sum;
            res.y = expf(val.y - row_max) / row_sum;
            res.z = expf(val.z - row_max) / row_sum;
            res.w = expf(val.w - row_max) / row_sum;
            probs_vec[i] = res;
        }
    }
    ```

- finally, let's take a look at the ncu results for the softmax kernels on my rtx 5090, M = 16384, N = 8192:

    ![Softmax kernel comparison](images/softmax-kernel-comparison.png)

- note that going from naive softmax (3 passes) to online softmax (2 passes) only cuts runtime by about 10%, not much...

- the biggest gain comes from splitting the work for each row across 1024 threads... runtime drops from 3.270 ms to 0.867 ms.

- with warp shuffles we reduce the number of `__syncthreads()` calls, and our runtime drops to 0.747 ms.

- then vectorizing the loads and stores using `float4` brings down the time to 0.671 ms.

- as you can see, we're pretty close to cudnn, only 2 µs apart... but cudnn achieved it with half of the occupancy...

- one thing worth mentioning is that softmax is memory bound. we do really little computation compared to the amount of memory that needs to be moved around...

- cudnn and our best solution both reach 86% dram throughput. cool... but what does that mean tho? how close are we to peak bandwidth?

- so our matrix takes 16384 x 8192 x 4 ~ 537 mb...

- since for softmax we need to read and write a matrix of exactly the same size, we have twice that... for a minimum of ~ 1074 mb.

- our fastest solution, the vectorized one, took 0.671 ms, so we get 1074 mb / 0.671 ms ~ 1.60 tb/s, which is around 1.60 / 1.792 ~ 89% of peak memory bandwidth.

- not bad at all... we're at ~86% dram throughput, which is not too far from the theoretical peak memory bandwidth.

- ok... let's leave it here for today. tomorrow we will keep optimizing kernels. stay around!

### Day 61

- today we continue with chapter 6 of cuda for llms: "optimizing our transformer kernels".

- yesterday we finished up with softmax optimizations, so today let's shift our focus to another fundamental operation: layer normalization.

- so why bother normalizing? normalization keeps our network activations on a similar scale... which helps to "stabilize" training.

- by "stabilize" here i mean keeping the values from becoming too large or too small, so the model stays "happy" learning...

- you know what they say, happy model, happy life :)

- as you might expect normalization comes in many flavors... layernorm and batchnorm are pretty common.

- layernorm normalizes across features for each token.

- batchnorm does it the other way around... one feature across the batch.

- important to mention that layernorm is pretty nice for transformers and sequence data... 

- why? because unlike batchnorm, it doesn't care about the batch dimension... we calculate it independently for each sample. the image below should make this clear...

    ![LayerNorm vs BatchNorm](images/layernorm-vs-batchnorm.png)

- btw, i covered layer normalization earlier in my cuda series, you can check it out here: https://github.com/pavelsimo/100-days-of-cuda#day-41

- ok... as usual, let's start with the [naive version of layernorm](books/cuda_llms/6_optim/layernorm/1_naive.cu), and we'll improve it over the coming days...

    ```c
    __global__ void layernorm(
        float* __restrict__ output,
        float* __restrict__ output_mean,
        float* __restrict__ output_rstd,
        const float* __restrict__ input,
        const float* __restrict__ weight,
        const float* __restrict__ bias,
        int N, int C
    ) {
        int row = blockIdx.x * blockDim.x + threadIdx.x;
        float eps = 1e-5f;

        if (row < N) {
            const float* input_row = input + row * C;
            float* output_row = output + row * C;

            // mean calculation
            float sum = 0.0f;
            for (int col = 0; col < C; ++col) {
                sum += input_row[col];
            }
            float mean = sum / C;
            
            // variance calculation
            float sq_sum = 0.0f;
            for (int col = 0; col < C; ++col) {
                float diff = input_row[col] - mean;
                sq_sum += diff * diff;
            }
            float var = sq_sum / C;
            
            // normalization
            float rstd = 1.0f / sqrtf(var + eps);
            for (int col = 0; col < C; ++col) {
                float norm = (input_row[col] - mean) * rstd;
                output_row[col] = norm * weight[col] + bias[col];
            }

            output_mean[row] = mean;
            output_rstd[row] = rstd;
        }
    }
    ```

- so here each thread handles one row.

- we calculate the mean and the variance for the row, then normalize the given input matrix using the calculated values.

- note that we're reading `input_row[col]` three times... once for the mean, once for the variance and once for normalization, usually not a nice thing...

- also we have a bunch of uncoalesced memory accesses... because threads in a warp are reading different rows.

- alright... let's leave it here for today. tomorrow we'll start optimizing layernorm. stay around!

### Day 62

- today we continue with chapter 6 of cuda for llms: "optimizing our transformer kernels".

- we are still missing two more layernorm optimizations, so let's go! 

- by now it should be clear that when we're dealing with a row of numbers, it makes sense to split the work among threads... 

- this helps not only with parallelization, but also with coalescing. usually this pattern looks like this:

    ```c
    for (int i = tid; i < C; i += blockDim.x) {
        // do work!
    }
    ```

- now when thinking about doing that, we usually have two paths we can take: warp-per-row or block-per-row. what is the difference?

- for the warp-per-row approach we use 32 threads per row... this lets us use warp-level primitives like `__shfl_down_sync` and `__shfl_sync` to exchange data between threads within the same warp.

- those operations are done at the register level, which means they're super efficient... even more efficient than going through shared memory.

- turns out that when we're dealing with small rows (~ 768 - 2048 elements), warp-per-row tends to outperform block-per-row, because it avoids the synchronization overhead.

- if we need more than 32 threads in a row we need to go for block-per-row. we can have up to 1024 threads per block, which is the cuda limit...

- as we already saw, when using this method we can no longer rely entirely on warp level primitives, so we must use shared memory to share state between threads. 

- this has some overhead, since now our program needs to make use of __syncthreads() to ensure that certain computations wait for all threads in the block before moving forward.

- this time the code is a bit long for the post, so here's the [block-per-row layernorm solution](books/cuda_llms/6_optim/layernorm/2_blockperrow.cu).

- for this kernel we use the block-per-row approach to calculate both the mean and the reciprocal of the standard deviation.

- once we have those we normalize the target input matrix using mean and rstd. this is the sequence of kernel calls.

    ```c
    row_mean<<<blocksPerGrid, threadsPerBlock>>>(output_mean, input, N, C);
    row_rstd<<<blocksPerGrid, threadsPerBlock>>>(output_rstd, output_mean, input, N, C);
    layernorm<<<grid, threads>>>(output, output_mean, output_rstd, input, weight, bias, N, C);
    ```

    ![Warp or block per row?](images/warp-or-block-per-row.png)

- alright... let's leave it here for today. tomorrow we'll keep optimizing layernorm with the warp-per-row approach. stay around!

### Day 63

- today we continue with chapter 6 of cuda for llms: "optimizing our transformer kernels".

- let's now shift our attention to the warp-per-row version of layernorm.

- yesterday when we spoke about the warp-per-row version, do you remember we mentioned we're constrained to 32 threads per row?

- this is true, but here's the thing... we are not forced to only have one warp per block :)

- wait what?

- ok, let me explain... our unit of indivisible work is the warp. as long as we're in warp world, we can use our magical `__shfl_down_sync` and all that good stuff...

- so... the trick boils down to doing some thread index arithmetic so each warp handles individual rows. this way we can have multiple warps per block...

- ok, ok, ok... but how does this even help? at the end of the day we still have one warp per row, right? why would putting more warps in a block help us here?

- the devil is in the details my friend... in a perfect world you could run all the blocks you want, and life would be good!

- but... gpus have limits on resident warps and blocks per SM.

- for instance, my rtx 5090 has 170 SMs, and each SM can hold a maximum of 24 blocks and 48 warps at a time.

- to understand what this means, let's do some simple math... 

- how many warps can we fit? (assuming not other limits)

    ```text
    1 warp per block
    24 blocks x 1 warp = 24 warps
    24 / 48 = 50% occupancy

    2 warps per block
    24 blocks x 2 warps = 48 warps
    48 / 48 = 100% occupancy
    ```

- see the problem? with one warp per block, we hit the 24 block limit while half the warp slots are still empty... :(

- because the way those limits for the SM work is that whatever resource you ran out first this is "the limit" :)

- now... with two warps per block, we can fit twice as many rows on the same SM... because those 24 blocks now have 48 warps doing work.

- why does that help? clearly the scheduler has more chances to find another warp that is ready to run, so this might help with hiding latency, but we still need to profile to be sure...

- ok... with that out of the way let's have a look at the code.

    ```c
    __global__ void layernorm(
        float* __restrict__ output,
        float* __restrict__ output_mean,
        float* __restrict__ output_rstd,
        const float* __restrict__ input,
        const float* __restrict__ weight,
        const float* __restrict__ bias,
        int N, int C
    ) {
        const int lane_id = threadIdx.x % WARP_SIZE;
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int num_warps = blockDim.x / WARP_SIZE;
        
        int row = blockIdx.x * num_warps + warp_id;
        float eps = 1e-5f;
        if (row < N) {
            const float* input_row = input + row * C;
            float* output_row = output + row * C;

            // mean calculation
            float sum = 0.0f;
            for (int col = lane_id; col < C; col += WARP_SIZE) {
                sum += input_row[col];
            }
            sum = warp_reduce_sum(sum);
            float mean = __shfl_sync(0xffffffff, sum, 0) / C;

            // variance calculation
            float sq_sum = 0.0f;
            for (int col = lane_id; col < C; col += WARP_SIZE) {
                float diff = input_row[col] - mean;
                sq_sum += diff * diff;
            }
            sq_sum = warp_reduce_sum(sq_sum);
            float var = __shfl_sync(0xffffffff, sq_sum, 0) / C;

            // normalization
            float rstd = rsqrtf(var + eps);
            for (int col = lane_id; col < C; col += WARP_SIZE) {
                float norm = (input_row[col] - mean) * rstd;
                output_row[col] = norm * weight[col] + bias[col];
            }

            if (lane_id == 0) {
                output_mean[row] = mean;
                output_rstd[row] = rstd;
            }
        }
    }
    ```

- two things in this code are worth explaining. the first is how we calculate the current `row`, and the other is `__shfl_sync`. the rest we have already seen in our series so far...

- for both i'm leaving images below. again, it's easier to explain this in a visual way...

- ah almost forgot... yesterday we needed three kernel launches, this time we pack everything into a single kernel, which is nice!

    ![one block for four rows](images/one-block-four-rows.png)

    ![__shfl_sync](images/__shfl_sync.png)

- alright... let's leave it here for today. tomorrow we'll compare the profile results for all the layernorm optimizations we've tried so far. stay around!

### Day 64

- today we continue with chapter 6 of cuda for llms: "optimizing our transformer kernels".

- ok... so we already saw three versions of layernorm: naive, block-per-row (three kernels), warp-per-row.

- i ran ncu on my 5090, numbers below...

    ![Layernorm kernel comparison](images/layernorm-kernel-comparison.png)

- the biggest jump comes from moving away from the naive version. both optimizations give us a little over 2x speedup...

- note how occupancy goes from 8.3% in the naive version to almost 90% for both other solutions. we're not keeping those SMs busy in the naive one.

- there is not too much difference between the durations of the block-per-row and warp-per-row versions. both versions are hitting around 86% of peak DRAM bandwidth. looks like we're memory bound again, just like in gemv...

- what would it take to improve from here? one weakness of our warp-per-row kernel is that we read the same input row three times. once for the mean, once for the variance and once for normalization. if we read a "tile" of memory with several rows, our threads can speed up the work...

- i'll leave it as an exercise for the motivated reader. take the warp-per-row version and try that, see how much the runtime improves :)

- last day of the year guys... thank you all for reading my posts and for all the support throughout 2026! next year will be awesome... stay around!!

### Day 65

- today we continue with chapter 6 of cuda for llms: "optimizing our transformer kernels".

- let's focus on another fundamental operation: top-k.

- top-k is a key operation for moe. once our neural network passes through the gating network it needs to select the k experts with the highest scores, so top-k to the rescue...

- ok... let's start with the [naive solution](books/cuda_llms/6_optim/topk/1_naive.cu):

    ```c
    __global__ void topk(
        const float* __restrict__ scores,
        float* __restrict__ values,
        int* __restrict__ indices,
        bool* __restrict__ selected,
        int N, int K
    ) {
        if (blockIdx.x != 0 || threadIdx.x != 0) {
            return;
        }
        
        for (int k = 0; k < K; ++k) {
            float max_val = -INFINITY;
            int max_idx = -1;

            for (int i = 0; i < N; ++i) {
                if (!selected[i] && scores[i] > max_val) {
                    max_val = scores[i];
                    max_idx = i;
                }
            }

            if (max_idx >= 0) {
                selected[max_idx] = true;
                values[k] = max_val;
                indices[k] = max_idx;
            }
        }
    }
    ```

- first, this is what i called a "fake" kernel, a sequencial (cpu) algorithm disguised as a parallel kernel :)

- this kernel is launched as follows: 

    ```c
    topk<<<1, 1>>>(scores, values, indices, selected, N, K);
    ```

- here `<<<1, 1>>>` means one block and one thread... technically we don't need the check for this launch. it's just insurance in case "someone" launches more blocks or threads by mistake. that way only thread 0 in block 0 does the work.

- so we loop `K` times, remember top-k? 

- and for each loop we find the maximum value that has not been selected yet.

- if we find "something" we store both its value and index in the arrays values and indices, and mark that index as selected so it cannot be reused.

- not too hard to see this is as "naive" as it gets... complexity O(K x N), sequential "fake" kernel, etc...

- it's important to note that top-k is not a trivial operation to parallelize, we will see why as we progress with the optimizations.

    ![Naive top-k](images/top-k-naive.png)

- alright... let's leave it here for today. tomorrow we'll put more than one thread to work on top-k :) stay around!


