# Experiment grids in ComfyUI-LoraGrid

**Design proposal · 29 December 2026 · Implementation pending**

Start from a picture or the open ComfyUI workflow. Choose what to vary, generate
the comparisons once, then browse the same results by any two dimensions.
Keep one seed and prompt in view while comparing settings. Step to another
seed or prompt without losing the comparison or the crop.

This extends the [original LoRA grid design](2026-03-08-lora-grid-search-design.md).
Keep the existing command-line entry points. Add a ComfyUI extension and a
local HTML explorer over the same experiment data. Normal **Run** and its
seed randomization keep their current behavior.

## Two experiments the design must handle

### Which LoRA works, and at what strength?

Pick four style LoRAs from a folder. Put style on rows and strength on columns.
Use strengths 0.4, 0.6, 0.8, 1.0 and 1.2. Keep the checkpoint, source, sampler,
text and seed fixed. Show the unmodified model beside the grid as a pinned
reference. Four styles × five strengths plus one baseline gives **21 jobs per
seed and prompt**. Four seeds and two prompts give 168 jobs. The baseline
must change when the user changes seed or prompt.

Next, hold the chosen style fixed and compare two enhancement LoRAs. Set each
strength independently to 0, 0.5 or 1.0. This gives a 3 × 3 grid. The origin
is the style alone, the edges isolate each enhancement, and the interior shows
their interaction. Keep stack order explicit. Swapping the displayed axes
must never swap the order in which the model applies the LoRAs.

### How do sampling steps and denoise affect surface detail?

Suppose a Z-Image Turbo batch uses four random seeds at each of
0.40, 0.45 and 0.50 denoise for both 9 and 16 steps. Those 24 images have
24 different seeds. A gallery can show them together. It cannot establish
what changed for a particular seed.

Open one 16-step PNG and select **Compare this seed** to see the first page.

```text
Detail test    Z-Image Turbo    Prompt 1 of 2    Seed 1 of 4    Paint
                                 Denoise
Steps              0.40             0.45             0.50
    9              missing          missing          missing
   16              missing          source           missing

[Queue 5 missing]    [Pin source]    [Link zoom]    [Paint / Layer]
```

Here the source ran at 0.45. If its provenance checks out, five more jobs
complete that page. Four seeds × two prompts × two step counts × three
denoise values give **48 cells**. Each job saves a raw painting and a
transparent layer, so a fresh run produces 96 PNGs. Choosing another output
in the viewer costs no generation. Adding 0.55 later adds 16 cells.

## User flow

1. **Capture.** Open *LoraGrid* from the ComfyUI sidebar. Capture the canvas
   or load a PNG containing a ComfyUI prompt. Show the source preview,
   selected outputs, active sampler, effective prompt, seed and input files.
   Keep the editable workflow and the executable prompt as separate snapshots.
   A PNG with only an executable prompt can run, but cannot promise canvas
   restoration. A plain image can serve as a reference only.
2. **Choose dimensions.** Pick a control on the canvas or select a named
   input from a searchable list. Offer ordered lists, inclusive decimal
   ranges, model and LoRA pickers, named prompt variants and saved presets.
   Use the installed node's types, choices and limits. Show what stays fixed.
3. **Choose seeds.** Reuse the selected image's seed, enter a list, or draw
   N distinct seeds once. Show and persist the actual integers before queueing.
   Use the same list for every prompt and setting. A new random set is an
   explicit action. The sampler's normal control-after-generate setting
   cannot advance a grid seed.
4. **Preview.** Show logical cells, unique jobs, output files, existing
   matches, invalid combinations and missing inputs. Show time and disk
   estimates from comparable completed jobs, or mark them unknown. Let the
   user start with one page or a selection before committing to the full run.
5. **Run and inspect.** Open the explorer immediately. Fill cells as jobs
   finish. Pause, resume, retry failures, extend a dimension or stop after
   the current job. Closing the page leaves a server-owned run intact.
6. **Keep a result.** Open the full image, copy its prompt and settings, or
   load a copy of the exact workflow into a new tab with seeds fixed. Keep
   the experiment and the user's working canvas unchanged.

## Experiment model

An **experiment** owns a frozen source, ordered dimensions, bindings,
constraints, named output roles and successive saved revisions. A **cell**
is one complete assignment of values, including the seed and prompt. A
**job** renders one distinct effective assignment. A job may supply multiple
cells when their effective inputs are identical. An **attempt** records one
submission of a job. **Artifacts** belong to an attempt, output node and
image index. A view is a projection of the data and has no effect on jobs.

Use stable IDs for dimensions and values. Display names, file stems, row
numbers and sort order are unsuitable identifiers. Store exact decimal
values and expand ranges with decimal arithmetic before converting at the
ComfyUI seam. Preserve seed zero. Serialize seeds as decimal strings across
the browser seam and preserve the original integer through parsing and
submission. Reject a lossy frontend round trip. Save exact prompt text,
including whitespace, alongside a short label.

An illustrative fragment of a saved experiment follows. IDs refer only to
this captured graph. The editor generates these bindings.

```yaml
version: 1
source: snapshots/detail-test
outputs:
  paint: {node: "48", index: 0}
  layer: {node: "56", index: 0}
dimensions:
  - id: seed
    target: {node: "25", input: seed}
    values: ["1051124135868190", "527807685374867"]
  - id: prompt
    target: {node: "5", input: value}
    values: [studio, illustration]
  - id: steps
    target: {node: "25", input: steps}
    values: [9, 16]
  - id: denoise
    target: {node: "62", input: value}
    values: ["0.40", "0.45", "0.50"]
prompts:
  studio: "Studio lighting, brushed bronze and a neutral grey background."
  illustration: "Graphic illustration, fine ink lines and flat colors."
```

The example has 24 cells. The source snapshot contains the fixed graph,
including checkpoint, scheduler, CFG, input references and selected branch.
The file format needs a version and migration tests. Save the resolved LoRA
and checkpoint lists so a new file appearing in a folder cannot change a
resumed run.

## Binding the graph

Start from the selected output nodes and trace their dependencies. Offer
only targets that can affect those outputs. Resolve known switches using
their actual boolean source. For each requested branch, show the selected
path and re-evaluate it after applying the branch choice. A denoise wire
from a float primitive targets that primitive's value. Show all consumers
before editing a shared input. Preserve the link so filename logic and
sampling agree.

The example workflow contains four samplers. A first-match lookup can
silently change MOSS while Z-Image runs. For the captured Z-Image example,
sampler 25 reads denoise from 62 and the shared prompt from 5. Discover
these from the graph. Never bake them into the extension. When several
samplers contribute, bind each seed explicitly or pin the others at their
captured values. Display the policy for second passes and refiners.

A model dimension can select compatible weights in one loader or a named
branch preset. Each preset maps logical dimensions to its actual nodes and
keeps its required encoder, VAE, controls and sampling defaults together.
Distinguish a checkpoint-only comparison from a comparison of complete
presets. Show every effective difference. Unsupported branches, incompatible
LoRAs, ambiguous targets and conflicting writes are visible before submission.
Exclude invalid cells with a reason. Never silently choose another sampler.

Clone the frozen graph for each job. Apply preset selection, resolve bindings,
apply dimension values and expand prompts, fix all stochastic inputs, then
validate the effective graph and output mapping. Keep the editable workflow
in sync with the submitted values, including linked widgets and fixed seed
controls. If a custom node cannot be mapped faithfully, explain what the
user must bind or mark replay unavailable. Do not execute an imported graph
merely because someone opened its PNG.

## LoRA semantics

- A slot has an ordered position, loader binding, enabled state, relative
  model path and model strength. Expose CLIP strength separately where the
  loader supports it. Offer linked strengths as an explicit convenience.
- Support one-of-N file choice, the same LoRA at multiple weights, and
  independent strengths for multiple slots. Treat a named stack as one
  choice when the user wants to change several values together.
- In the style experiment, disable only the selected style slot for a
  **no style** reference. A **no LoRA** reference disables all experimental
  LoRAs. List any fixed adapters that remain, such as a depth control.
  Never label a reference with active fixed LoRAs as an unmodified model.
- Define off explicitly per loader. A zero model strength can leave CLIP
  active. Reuse an off result only when the effective graph really agrees.
  Preserve unrelated slots and validate capacity against the installed node.
- Default to identical text. Optionally associate trigger phrases with a
  LoRA and expand a named placeholder in stack order. Show the final text
  before running and in the viewer. Mark this as a prompt change. Compare
  against a trigger-only control if isolating the weight effect matters.
- Support native LoRA loaders and the existing rgthree stack formats through
  their own adapters. Check each node's actual input layout. A conventional
  loader chain and a packed stack need different edits. A grid with no
  LoRA dimension needs no LoRA loader.

## Queue, persistence and repeatability

The extension registers a sidebar and local routes for previewing a draft,
starting a revision, controlling a run, reading its progress and fetching
artifacts. The server validates the draft again at start. Reject a stale
preview when the graph or resolved files have changed. The CLI can use the
same runner standalone against an existing ComfyUI installation. Give each
experiment one writer at a time. When the extension is running, route CLI
work through it so both entry points share the queue limit.

Keep the durable record under an experiment directory in the configured
output root. Use a versioned manifest and immutable source snapshots, a
single-writer local SQLite index for revisions, cells, attempts and artifacts,
and per-job files for effective prompts, workflows and images. Put writable
database state on a local filesystem suitable for SQLite. If the image root
is synced or mounted, keep the live index in ComfyUI user storage and export
a portable manifest beside the images. Build the viewer from recorded data
without scanning filenames for settings.

Use a content fingerprint over the resolved generation graph, active model
and LoRA hashes, input image and mask hashes, prompt text, seeds, sampler
settings and relevant software versions. Include the output processing
graph and roles. Exclude canvas positions, UI labels, queue IDs and managed
destination prefixes. Preserve order where it affects generation. Cache file
hashes with file identity, size and modification time, and recheck when
changed. Record ComfyUI, extension, custom node, backend, device and precision
details. Flag unknown dependencies and changed environments. Comparable
inputs are reproducible by design. Identical pixels across devices or backend
changes are not guaranteed.

- Generate assignments lazily in stable order. Prioritize a requested page,
  then group remaining jobs by loaded model where possible. The seed list
  and artifact identity are independent of execution order.
- Keep one outstanding grid submission per ComfyUI instance. The extension
  owns the runner outside graph execution. Queueing a child prompt and
  waiting inside a running node could block the same queue. Submit through
  ComfyUI's normal validation and queue path. Do not mutate global settings
  or clear unrelated jobs.
- Persist an attempt ID and unique output namespace before submission. Record
  the returned prompt ID immediately. Track pending, submitted, running,
  complete, failed, cancelled and uncertain attempts. Pause stops new
  submissions. Cancel only owned pending jobs. Let an active job finish by
  default. A disconnect or timeout leaves an uncertain attempt.
- On restart, reconcile against queue, history and saved files before
  retrying. An uncertain submission with no evidence needs an explicit
  retry decision. Preserve earlier attempts. Resume skips verified complete
  jobs. Missing or corrupt artifacts need repair. Never overwrite a good
  result with a retry.
- Collect by prompt ID, selected output node ID, role and image index.
  Ignore previews. A job completes only after all required outputs exist
  and decode successfully. Scope managed save prefixes by experiment,
  model, denoise, job, attempt and role. Keep paint and layer distinct even
  if ComfyUI gives them the same counter. Show the final Windows path when
  the output root is mapped to Windows.
- Extend by adding values to a new revision. Reuse verified matching jobs
  and show the delta before running. A changed input under an old name
  invalidates the match. Keep old revisions browsable.
- Import existing PNGs read-only. Distinguish a verified match, an observed
  result with incomplete provenance, and a missing cell. Offer explicit
  adoption of an observed source with a visible provenance warning. Never
  silently substitute a different seed. Group the raw image and transparent
  layer from one submission as two outputs of one job. A gallery can group
  unmatched samples by setting.

## HTML explorer

Serve a local page from the extension. Also export a self-contained HTML
snapshot of a selected comparison with embedded images, metadata, CSS and
JavaScript for offline viewing. Show the estimated export size and let the
user choose full resolution or thumbnails. Offline viewing requires no
ComfyUI process. Queue and canvas actions belong to the live page.

- The user chooses **Rows** and **Columns** at runtime in the HTML explorer.
  Both dropdowns list the available dimensions, including seed and prompt.
  Allow any two distinct dimensions and provide a **Swap axes** button.
  Axis choices are optional viewer preferences. No choice is required to
  define or start an experiment.
- Allow changes while jobs run, after completion and in offline exports
  for the dimensions included in the export. Redraw from existing data
  without submitting jobs, changing queue order or creating a revision.
  For example, switch from steps × denoise to seed × denoise and keep
  the selected cell's step count as the new steps filter.
- Use selectors for every remaining dimension. Allow a single row
  for a one-dimensional sweep. Preserve numeric ordering and declared file
  order. Keep incompatible, missing, queued, failed and complete cells in
  their proper positions with text labels.
- Arrow keys move the selected cell. Brackets step between seeds. Shift
  plus brackets steps between prompts. Provide equivalent labeled buttons.
  When a dimension is an axis, move the highlight along that axis. Preserve
  the other settings, zoom, crop and pinned comparison. Ignore shortcuts in
  text inputs. Save view state independently of the experiment definition.
- Link pan and zoom using normalized image coordinates. Support full frame,
  1:1 inspection, reset, a shared crop such as face and shoulder, two pinned
  cells side by side and the original reference. Mark differing dimensions
  and aspect ratios. Do not stretch an image to imply alignment.
- Switch paint and layer for the whole grid. Offer a checkerboard and solid
  backgrounds for alpha. Show the effective prompt, negative prompt or
  zeroed conditioning, seeds, ordered LoRAs, selected model and settings
  differences on demand. Keep a fixed reference separate from a baseline
  that follows the current seed and prompt.
- Load thumbnails for the visible region and full images on demand. Update
  completed cells in place. Reconnect from persisted state without moving
  the selection. Escape labels and prompts, serve artifacts by known ID
  under the experiment root and refuse paths that escape it.

## Where the code belongs

| Module | Interface and responsibility |
|---|---|
| [Configuration](../../lora_grid/config.py) and [CLI](../../lora_grid/config_generator.py) | Translate existing YAML and sidebar choices into one validated experiment definition. |
| [Combinations](../../lora_grid/combinations.py) | Preview counts and stream assignments from that definition. Own ranges, exclusions, baselines and revision deltas. |
| [Metadata](../../lora_grid/metadata.py) and [workflow](../../lora_grid/workflow.py) | Capture and inspect a source, bind targets and compile one assignment into replayable graphs and provenance. |
| [Runner](../../lora_grid/grid_runner.py) and [ComfyUI client](../../lora_grid/comfy_api.py) | Start, pause, reconcile and resume work. Keep submission and history handling shared between CLI and extension. |
| Experiment store | Record attempts and artifacts, verify reuse and answer queries for a page of cells. |
| [Contact sheet](../../lora_grid/contact_sheet.py) and extension frontend | Render a projection of recorded cells. Share navigation and layout between live and exported HTML. |

Keep the extension entry point thin. The sidebar captures the current canvas
and calls the same planner as the CLI. Keep interactive terminal dependencies
out of extension startup. The existing `lora-grid-config` and `lora-grid-run`
commands should accept the current single-seed YAML without migration by
hand. Preserve explicit style lists, folder scans, enhancement strength lists
and existing output options. Add a regression fixture before changing each
behavior. Keep old generated sheets readable as static files.

## Delivery order and acceptance checks

1. **Matched comparisons.** Exercise the shared planner and compiler with
   synthetic source PNGs and graphs. Test seed zero, large integers, linked
   denoise, two active passes, four switched samplers, duplicate basenames,
   invalid bindings and immutable source data. Reordering axes or resuming
   must produce the same effective prompts. Verify the 21-job LoRA example
   and 48-cell sampling example including their baselines and extensions.
2. **Execution and recovery.** Use a fake queue and temporary image root to
   simulate dropped replies, lost history, another user's job, partial
   output, cancellation, stale files and a crash between submission and
   receipt. Confirm that paint and layer both survive, retry is explicit
   when uncertain and existing YAML still runs.
3. **Explorer and extension.** Start a run without axis choices. Change
   both axes during generation and again offline. Verify the selected cell
   stays in view and the queue is unchanged. Test swaps, next seed and prompt, linked
   crops, pinning, output switching, keyboard focus, live completion and
   opening the exported file offline. Confirm that loading a result recovers
   the effective settings and that ordinary Run still randomizes.
4. **Local smoke test.** On a small graph compare two LoRAs at two strengths
   plus the baseline over two seeds. Expect ten jobs. Then use a multi-sampler
   graph to compare 9 and 16 steps at three denoises. Verify the selected
   branch, both outputs and the recorded seed in each PNG. Keep source images,
   model files, private prompts and generated experiments outside this repo.

The first release targets local still-image workflows. Distributed workers,
automatic visual scoring and training are outside this design.
