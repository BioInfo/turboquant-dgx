# One Person, One GPU, One Day: What Happens When You Actually Test a Google AI Paper

**By Justin Johnson**

*Fair warning: this post gets into some AI infrastructure stuff. I'll try to keep it human. The short version is that Google published a paper claiming they can make AI models remember longer conversations using 75% less memory with no quality loss. I built their system, ran nearly 1,000 experiments, and found out they're right, but only sometimes. Also I crashed my own computer three times. The interesting part isn't the math. It's what one person can build in 48 hours when the tools are this good.*

---

Google dropped a paper on Tuesday. By Wednesday night, I had built their entire system from scratch, run nearly 1,000 experiments, discovered something the paper doesn't mention, and integrated it into my own inference engine. All on a single GPU, mostly with Claude Code doing the heavy lifting.

This isn't a story about quantization math. It's about what's possible when the tools get this good.

## The Paper

Google's TurboQuant (ICLR 2026) compresses the memory that AI models use to "remember" earlier parts of a conversation. Think of it like this: every time a chatbot reads your message, it stores notes about each word. Those notes pile up. A 32-billion parameter model running a long conversation can burn through 86 gigabytes of notes alone, on top of the 64 gigabytes the model itself occupies. On a 128GB GPU, you run out of room fast.

TurboQuant promises to shrink those notes by 4-6x with "zero accuracy loss." If true, a model that chokes on long documents could suddenly handle them.

I wanted to know if it's true.

## What I Built (and How Fast)

I read the paper Tuesday morning. By Tuesday night, I had:

- A complete TurboQuant library in Python (codebook generation, vector rotation, quantization, error correction)
- A custom GPU kernel that processes compressed data directly, no decompression needed
- An OpenAI-compatible API server
- 140 automated tests, each verified by three independent adversarial reviewers
- The whole thing running on my NVIDIA DGX Spark

Wednesday, I let two AI agents loose overnight. One explored 113 different quantization configurations. The other optimized my GPU kernel through 51 iterations. By morning, the kernel was 8.4x faster than where I started.

Then I wired it into Dendrite, an inference engine I built in Rust specifically for tree-structured AI reasoning. Dendrite already runs on GitHub. Adding TurboQuant compression to its memory management took a few hours. The compression numbers checked out: 3.88x at 4-bit, 8x at 2-bit, verified in both Python and Rust.

One person. One GPU. Under 48 hours.

## The Thing Google Doesn't Emphasize

Here's where it gets interesting.

The paper says 4-bit compression has "zero accuracy loss." They measure this by comparing the compressed notes to the originals using cosine similarity. They get 0.995 out of 1.0. That sounds great.

I got the same number. 0.995. The math checks out perfectly.

But 0.995 similarity on individual notes doesn't mean the model produces the same output. I asked a model "What is the capital of France?" and compared the answers:

- **Normal model:** "The capital of France is Paris."
- **4-bit compressed (small model):** "The answer is France."

The compressed version got confused. On a 0.6-billion parameter model, 4-bit compression produces the right answer only 50% of the time.

So I tested a bigger model. A 32-billion parameter model. Same question, same compression:

- **Normal model:** "Paris is a city located in the northern part of the country."
- **4-bit compressed:** "The capital of France is Paris. Paris is not only the political center..."

Different words, but completely correct. On the big model, even 3-bit compression (5x smaller notes) gets the right answer 100% of the time.

I ran nearly 1,000 experiments to be sure. That breaks down to 350 tests on the 0.6B model (50 prompts across 7 compression levels), 105 on the 32B model, 420 across a 4-model size curve at different compression levels, 105 cross-family tests on Mistral-7B, plus perplexity validation and kernel optimization runs. The pattern is clear.

The jump happens at 4 billion parameters. Below that, 4-bit compression starts breaking the output. The Qwen3-4B model handles 4-bit fine, scoring 100% top-1 match on simple questions. The 14B version drops to 87% at 4-bit. So models over about 4 billion parameters handle 4-bit fine.

I tested Mistral-7B to make sure this wasn't a Qwen-specific result. Same pattern: 3-bit compression, 100% top-1 match.

**Small models (under 4 billion parameters) need gentle compression.** 4-bit breaks them. 6-bit is safe.

**Large models (4 billion and up) handle aggressive compression just fine.** 3-bit works. The paper is right, but only for the models most companies actually deploy.

The paper doesn't emphasize this. Model size is the variable that determines whether their "zero loss" claim holds.

## Dendrite: Why I Built My Own Inference Engine

Most AI inference runs through Python frameworks that were designed for training, not serving. They load a 64GB model by copying the entire thing into system memory first, then moving it to the GPU. On my DGX with 119GB of system RAM, this crashed the machine three times trying to load a model that should fit.

So I use Dendrite, a Rust inference engine I built with Claude Code back in December. It loads models incrementally, manages GPU memory in pages (like an operating system manages RAM), and can fork a conversation into multiple branches instantly for tree search. When I added TurboQuant compression to Dendrite's page format, the memory savings are real: pages that were 512 bytes shrink to 132 bytes (4-bit) or 68 bytes (2-bit).

Here's what surprised me about compression and speed: when you add TurboQuant compression to HuggingFace (the standard Python inference framework), it actually gets slower, not faster. At 2,048 tokens of context, HF with compression runs at 15 tok/s versus 46 without it. The compression saves memory but the Python dequantize overhead kills speed. Dendrite with the same compression runs at 27 tok/s, 1.7x faster, because Rust doesn't have Python's interpreter overhead.

Dendrite loaded and ran Qwen3 on the GPU at 51 tokens per second with TurboQuant pages. No crashes. No Python overhead. 278 tests passing.

The combination of TurboQuant compression and Dendrite's paged memory means a 32B model that normally runs out of memory at 262K tokens of context can now handle 524K or more. That's the difference between summarizing a short article and processing an entire legal brief.

## What Claude Code Made Possible

I'm not a kernel engineer. I've never written a Triton GPU kernel from scratch before this week. But Claude Code doesn't care about my resume.

Tuesday: I described TurboQuant's algorithm. Claude Code implemented it, wrote tests, and red-teamed its own work with three parallel adversarial audits. It found 11 bugs before I ran anything in production.

Tuesday night: I pointed two autonomous agents at the codebase. One explored quantization parameters (113 experiments). The other optimized the GPU kernel (51 iterations, 8.4x speedup). Both finished in 15 minutes.

Wednesday: Claude Code built the Dendrite integration, fixed Rust compiler errors, added Qwen3 model support, and got end-to-end GPU inference running. I steered. It built.

This is the part that matters for anyone leading a technical team: the bottleneck has moved. It used to be "how many engineers do I need?" Now it's "what's the right question to ask?" One person with the right tools can do in 48 hours what used to take a team weeks.

## What I'm Applying Going Forward

Three things I'll carry from this experiment:

**Test the paper, not the abstract.** "Zero accuracy loss" meant something specific (cosine similarity on vectors) that doesn't translate directly to "the model says the same thing." Always run your own evaluation on your own use case.

**Model size determines your options.** If you're running a small model at the edge, be conservative with compression. If you're running a large model in the cloud, be aggressive. The safe bit width scales with model size.

**The tools have changed the math.** A single engineer with Claude Code and a DGX Spark can go from reading a paper to running 465 experiments in under 48 hours. That changes how quickly your team can evaluate new research, prototype solutions, and make informed decisions.

The TurboQuant library and Dendrite are both on GitHub. The 465 experiments, the autonomous agent results, and the full quality analysis are in the repository. Try it yourself.

---

*Justin Johnson is an AI/ML engineer and consultant. He writes about building things at the intersection of AI research and production engineering at Run Data Run.*
