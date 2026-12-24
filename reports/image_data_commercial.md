# Commercial-use data for the image detector (research, 2026-12-24)

Why: the shipped image head is trained on OpenFake (CC BY-NC 4.0), so LiveLens cannot be sold as is.
Checked each licence on the dataset's own page. Not legal advice; generator terms of service still need review.

## AI-image sets

| Set | Licence on its page | Commercial use | Generators | Notes |
|---|---|---|---|---|
| [jackyhate/text-to-image-2M](https://huggingface.co/datasets/jackyhate/text-to-image-2M) | MIT | Yes (FLUX.1-dev subsets: FLUX-dev licence allows outputs for commercial purposes, except training a FLUX competitor) | FLUX.1-dev, DALL-E 3 | Skip the LLaVA subset (real images) |
| [lesc-unifi/dragon](https://huggingface.co/datasets/lesc-unifi/dragon) | CC BY-SA 4.0 | Yes, share-alike applies to redistributed data | 25 open models (SD 1.5-3, SDXL, FLUX.1-schnell, PixArt, Kolors...) | 3.3 TB, use the small subsets |
| [ProGamerGov DALL-E 3 1M](https://huggingface.co/datasets/ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions) | MIT | Probably (scraped; OpenAI / Midjourney terms apply) | DALL-E 3, some Midjourney | 565 GB |
| [saberzl/So-Fake-Set](https://huggingface.co/datasets/saberzl/So-Fake-Set) | CC BY 4.0 | Unclear: real-image source not stated | 32 incl. SD3.5, FLUX.1-dev | 1.28 TB |
| Community Forensics, ELSA_D3, Defactify, AI-GenBench | NC, missing, or "contact author" | No / unclear | | Avoid |

## Real-photo sets

| Set | Licence | Commercial use |
|---|---|---|
| [Spawning/PD12M](https://huggingface.co/datasets/Spawning/PD12M) | Public domain / CC0 images, per-image licence column | Yes (museum-heavy: mix with everyday photos) |
| [madebyollin/megalith-10m](https://huggingface.co/datasets/madebyollin/megalith-10m) | Flickr CC0 / PD / no known restrictions | Yes, mostly (card estimates 1-2% constrained) |
| [Unsplash Lite](https://github.com/unsplash/datasets) | Commercial use allowed, no redistribution | Yes for training (25K photos) |
| [Open Images V7](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) | Images listed as CC BY 2.0 | Yes, with attribution; check per image |

## Recommended mix (5-10K images per class)
- AI: text-to-image-2M FLUX-dev + DRAGON small subsets + our own generations from open-weight models
  (FLUX.1-schnell, SD3.5, Kolors) using prompts from the real-photo captions, so content matches across classes.
- Real: Megalith-10m + PD12M, plus Unsplash Lite / Open Images for phone-photo realism.
- Gap: recent closed generators (GPT-image, Imagen, Midjourney v7, Ideogram, Recraft) have no clean dataset.
  Fill with a small self-generated set through their APIs after reading each service's terms.

## Risks
- Generator terms of service (OpenAI, Midjourney, Ideogram, Recraft) were not verified this session.
- Scraped sets: an uploader's MIT tag does not prove they held the rights.
- Shortcut learning: match subject matter, JPEG and resize pipelines across real and AI, or the model learns content.
- Not checked: JourneyDB (gated), GenImage, ImagiNet, Semi-Truths, Chameleon.
