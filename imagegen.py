"""Photo-style pictures made on this PC's graphics card: free, with no key and no daily limit.

The model is RealVisXL V5.0 Lightning (SDXL, openrail++ licence), which needs only a few steps per picture.
On an 8 GB card the parts take turns: the text encoders read every prompt first and leave, then the
picture model and the decoder stay on the card for the whole batch.
"""
from __future__ import annotations

import gc
import importlib.util
import logging
import re
import threading
from pathlib import Path

from local_runtime import ROOT

log = logging.getLogger('imagegen')
MODEL_REPO = 'SG161222/RealVisXL_V5.0_Lightning'
MODEL_DIR = ROOT / 'models' / 'realvisxl-lightning'
MODEL_FILES = ('model_index.json', 'unet/diffusion_pytorch_model.fp16.safetensors', 'vae/diffusion_pytorch_model.fp16.safetensors',
               'text_encoder/model.fp16.safetensors', 'text_encoder_2/model.fp16.safetensors')
# The SDXL decoder fixed to work in half precision (MIT licence): three times less memory, so it fits beside
# the picture model on an 8 GB card.
DECODER_REPO = 'madebyollin/sdxl-vae-fp16-fix'
DECODER_DIR = ROOT / 'models' / 'sdxl-vae-fp16-fix'
WIDE = (1344, 768)  # SDXL's own 16:9 size; the editor enlarges it to 1920x1080.
STEPS, GUIDANCE = 6, 1.0  # Measured: as photo-like as guidance 1.5, and 3.3 s a picture instead of 5.4 s.
# Added to every prompt so the pictures look like one photographer's work, not like renders.
LOOK = 'RAW photo, shot on a full-frame camera, 35mm lens, natural light, realistic skin and materials, sharp focus, high detail'
NEGATIVE = ('cartoon, illustration, painting, drawing, anime, cgi, 3d render, plastic skin, text, letters, watermark, logo, '
            'signature, caption, frame, deformed hands, extra fingers, extra limbs, blurry, low quality, oversaturated')
# Fear stories (genre.py) are told in the dark, but a dark documentary still is not a grey one: deep blacks, one
# clearly lit subject and contrast. The look before this one ("night or dusk, one practical light source, deep
# shadows, cool desaturated colours, light fog, ...") made nearly every picture of the Mary Celeste rehearsal the
# same flat, foggy mid-grey, put a lamp into many, and ran past the painter's 77 tokens, so its end was never read.
# Where the light comes from is said per picture (FEAR_LIGHTS, fear_prompt); fog only where a description asks.
FEAR_LOOK = ('RAW photo, 35mm film still, low-key, high contrast, deep black shadows, subject picked out by cold '
             'light, cold muted colours, fine film grain, sharp focus')
FEAR_LOOK_CORE = 6  # FEAR_LOOK's parts up to the lit subject: kept before the story's region (fear_prompt).
LOOKS = {'explainer': LOOK, 'fear': FEAR_LOOK}
# A told story happens by day as often as by night, and its real photos are daylight. Its first video was painted as night
# from end to end ("they got to the island around noon" over a black sky), and everything looked like one murky blue
# painting. By day the same painter makes what looks like a still of a real film (by_day; 25 Dec 2026, looked at by eye).
DAY_LOOK = ('RAW photo, 35mm documentary film still, soft overcast daylight, natural muted colours, gentle contrast, '
            'fine film grain, sharp focus')
DAY_LIGHTS = {'outside': ('flat grey overcast sky, soft daylight', 'pale daylight, low cloud', 'grey daylight after rain'),
              'inside': ('soft grey daylight from a small window', 'dim grey daylight, deep soft shadows')}
DAY_LIT = re.compile(r'\b(?:daylight|overcast|midday|noon)\b', re.I)
AT_NIGHT = re.compile(r"\b(?:night|nights|midnight|dusk|dark(?:ness)?|evening|sunset|moon\w*|stars?|starlight|torch\w*|lanterns?|candles?|"
                      r"after dark|lit the lamp|before dawn)\b", re.I)


def look_for(genre: str | None) -> str:
    """The look added to every picture of a video of this genre. Anything unknown is an explainer."""
    return LOOKS.get(genre, LOOK)


class ImageError(RuntimeError):
    """A picture could not be made. The message is safe to show."""


def painter_ready(folder: Path = MODEL_DIR) -> bool:
    """True when the picture model is on disk and a graphics card can run it."""
    if not all((Path(folder) / name).is_file() for name in MODEL_FILES):
        return False
    # Found, not imported: importing them takes seconds, and this is asked every time the page opens.
    return all(importlib.util.find_spec(name) is not None for name in ('torch', 'diffusers', 'transformers'))


FOOTWEAR = r'(?:boots?|shoes?|sandals?|slippers?)'
# Hands that write came out as three, twice: the page is painted without them.
WRITING_HANDS = re.compile(r"\b(?:an?|the|two|his|her) (?:[\w'-]+ ){0,4}hands? (?:writing|scribbling|signing)(?: in| on)? (?:an?|the|his|her) ((?:[\w'-]+ ){0,4}"
                           r"(?:diary|diaries|notebook|logbook|log|letter|note|book|paper|page|journal|form))\b(?: with an? (?:[\w'-]+ )?(pen|pencil))?", re.I)
EMPTY_PAIR = re.compile(rf"(?<!in )(?<!wearing )\b(?:an? |one |the |his |her )?(?:empty |single )?(?<!in a )(?<!wearing a )pair of (?:empty )?((?:(?!(?:and|or|of|the|a|an|his|her|by|with|near|next|beside|behind|under|over|on|in|at|to|from)\b)[\w'-]+,? ){{0,5}}{FOOTWEAR})\b", re.I)
CLOTHES = r'(?:gloves?|mittens?|coats?|overcoats?|jackets?|caps?|hats?|uniforms?|dress(?:es)?|trousers|socks?|oilskins?|shirts?)'


class Painter:
    """Makes pictures from descriptions. One at a time: the graphics card holds one job."""

    def __init__(self, folder: Path = MODEL_DIR, steps: int = STEPS, guidance: float = GUIDANCE):
        self.folder, self.steps, self.guidance = Path(folder), steps, guidance
        self.pipe = None
        self.retouch = None
        self.lock = threading.Lock()

    def load(self) -> None:
        if self.pipe is not None:
            return
        if not painter_ready(self.folder):
            raise ImageError('The picture model is not installed. Run: .\\.venv\\Scripts\\python.exe download_models.py --pictures')
        import torch
        if not torch.cuda.is_available():
            raise ImageError('Making pictures needs an NVIDIA graphics card, and none was found.')
        from diffusers import AutoencoderKL, EulerAncestralDiscreteScheduler, StableDiffusionXLPipeline
        from diffusers.utils import logging as chatter
        chatter.set_verbosity_error()
        chatter.disable_progress_bar()
        extra = {}
        if (DECODER_DIR / 'diffusion_pytorch_model.safetensors').is_file():
            extra['vae'] = AutoencoderKL.from_pretrained(str(DECODER_DIR), torch_dtype=torch.float16, local_files_only=True)
        pipe = StableDiffusionXLPipeline.from_pretrained(str(self.folder), torch_dtype=torch.float16, variant='fp16',
                                                         use_safetensors=True, local_files_only=True, **extra)
        # Measured on this model: the most photo-like of the samplers tried, at 6 steps.
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing='trailing')
        pipe.set_progress_bar_config(disable=True)
        # Decoding in tiles keeps the whole job inside 8 GB: 3 s a picture instead of 17 s when memory spills over.
        pipe.vae.enable_tiling()
        self.pipe = pipe

    def close(self) -> None:
        """Give the graphics card back (the video encoder and the voice may want it)."""
        with self.lock:
            self.pipe = self.retouch = None
            gc.collect()
            try:
                import torch
                torch.cuda.empty_cache()
            except ImportError:
                pass

    def _read(self, prompts: list[str], negative: str) -> list[tuple]:
        """Turn the prompts into what the picture model reads; the text encoders then leave the card."""
        import torch
        pipe = self.pipe
        pipe.unet.to('cpu')
        torch.cuda.empty_cache()
        pipe.text_encoder.to('cuda')
        pipe.text_encoder_2.to('cuda')
        read = []
        with torch.no_grad():
            for prompt in prompts:
                parts = pipe.encode_prompt(prompt=prompt, negative_prompt=negative, device='cuda',
                                           do_classifier_free_guidance=self.guidance > 1)
                read.append(tuple(None if part is None else part.to('cpu') for part in parts))
        pipe.text_encoder.to('cpu')
        pipe.text_encoder_2.to('cpu')
        torch.cuda.empty_cache()
        pipe.unet.to('cuda')
        pipe.vae.to('cuda')
        return read

    @staticmethod
    def unworn(prompt: str) -> str:
        """The prompt as the painter must read it: "a pair of worn boots" was painted on somebody's bare legs, twice."""
        text = re.sub(rf"\b(?:well-|much-)?worn,? (?=(?:[\w'-]+,? ){{0,5}}{FOOTWEAR}\b)", 'scuffed old ', prompt, flags=re.I)
        text = re.sub(rf"\b(?:well-|much-)?worn,? (?=(?:[\w'-]+,? ){{0,5}}{CLOTHES}\b)", 'faded old ', text, flags=re.I)
        text = WRITING_HANDS.sub(lambda found: f"an open {found[1]} lying flat with a {found[2] or 'pencil'} across it, nobody there", text)
        if EMPTY_PAIR.search(text):   # Nobody in them, said before and after the word; "World War II" alone brings a soldier's legs.
            text = EMPTY_PAIR.sub(r'two abandoned empty \1, standing alone, open at the top, nothing in them,', text, count=1)
            text = re.sub(r',\s*,', ',', re.sub(r'\b(?:the )?(?:Second |First )?World War(?: II?| One| Two)?\b,? ?', '', text))
        return text

    def paint(self, prompts: list[str], *, seeds: list[int] | None = None, size: tuple[int, int] = WIDE,
              look: str = LOOK, negative: str = NEGATIVE, on_picture=None, stop=None) -> list:
        """One PIL picture per prompt. on_picture(index, picture) is called as each is finished. stop (an
        Event) ends the batch early: the pictures made so far are returned."""
        if not prompts:
            return []
        import torch
        with self.lock:
            self.load()
            pipe = self.pipe
            read = self._read([f'{prompt}, {look}' if look else prompt for prompt in map(self.unworn, prompts)], negative)
            pictures = []
            for index, (embeds, negative_embeds, pooled, negative_pooled) in enumerate(read):
                if stop is not None and stop.is_set():
                    break
                seed = seeds[index] if seeds else 1000 + index
                with torch.no_grad():
                    picture = pipe(prompt_embeds=embeds.to('cuda'), pooled_prompt_embeds=pooled.to('cuda'),
                                   negative_prompt_embeds=None if negative_embeds is None else negative_embeds.to('cuda'),
                                   negative_pooled_prompt_embeds=None if negative_pooled is None else negative_pooled.to('cuda'),
                                   width=size[0], height=size[1], num_inference_steps=self.steps,
                                   guidance_scale=self.guidance,
                                   generator=torch.Generator('cuda').manual_seed(seed)).images[0]
                pictures.append(picture)
                if on_picture:
                    on_picture(index, picture)
            return pictures

    def repaint(self, picture, mask, prompts: list[str], *, seeds: list[int] | None = None, strength: float = 0.95,
                look: str = LOOK, negative: str = NEGATIVE, steps: int | None = None) -> list:
        """The same picture with the white part of mask painted anew, once per prompt. The rest stays as it is,
        to the pixel: that is how one presenter gets many poses in one unchanged studio."""
        import torch
        from diffusers import StableDiffusionXLInpaintPipeline
        from PIL import Image, ImageFilter
        with self.lock:
            self.load()
            if self.retouch is None:
                self.retouch = StableDiffusionXLInpaintPipeline(**self.pipe.components)
                self.retouch.set_progress_bar_config(disable=True)
            read = self._read([f'{prompt}, {look}' if look else prompt for prompt in prompts], negative)
            soft = mask.convert('L').filter(ImageFilter.GaussianBlur(12))
            pictures = []
            for index, (embeds, negative_embeds, pooled, negative_pooled) in enumerate(read):
                seed = seeds[index] if seeds else 2000 + index
                with torch.no_grad():
                    made = self.retouch(
                        image=picture, mask_image=mask, strength=strength,
                        prompt_embeds=embeds.to('cuda'), pooled_prompt_embeds=pooled.to('cuda'),
                        negative_prompt_embeds=None if negative_embeds is None else negative_embeds.to('cuda'),
                        negative_pooled_prompt_embeds=None if negative_pooled is None else negative_pooled.to('cuda'),
                        width=picture.width, height=picture.height, num_inference_steps=steps or self.steps + 4,
                        guidance_scale=self.guidance, generator=torch.Generator('cuda').manual_seed(seed)).images[0]
                pictures.append(Image.composite(made, picture, soft))
            return pictures


# ----- Sentence pictures: period first, the description's own art style, and a check of what was painted -----
# The painter reads only the first 77 tokens of a prompt, and at GUIDANCE 1.0 it ignores the negative prompt, so
# what must be true of a picture has to come first in the positive one. The Napoleon test video (run 0365a28d)
# showed 1810s sentences with modern people and things: the period a description named came late, after its
# subject, and LOOK's camera words pulled it to today.
DECADE = r"(?:(?:early|late|mid)[- ])?(?:1[0-9]|20)[0-9]0s"
CENTURY = (r"(?:(?:early|late|mid)[- ])?(?:\d{1,2}(?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|seventh|eighth|"
           r"ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|nineteenth|"
           r"twentieth)[- ]century")
# A year, but not a count ("1500 soldiers"), a measure ("a 1500-page book") or an amount ("$1800").
YEAR = (r"(?<![\d$\u00a3\u20ac.,])(?:1[0-9]{3}|20[0-2][0-9])(?![\d-])(?!s\b)(?!\s+(?:soldiers|men|women|people|troops|"
        r"coins|pages|miles|years|feet|foot|metres|meters|km|kilometres|dollars|pounds|francs|ships|horses|guns|cannons|"
        r"times|copies|words|steps)\b)")
NAMED_ERA = (r"(?:medieval|mediaeval|victorian|edwardian|georgian|regency|napoleonic|elizabethan|tudor|renaissance|"
             r"baroque|viking|ancient (?:roman|greek|egyptian|rome|greece|egypt|china|chinese|persian|mesopotamian)|"
             r"roman empire|bronze age|iron age|stone age|prehistoric|wild west|old west|colonial|prohibition|"
             r"great depression|cold war|world war (?:ii|i|one|two|1|2)|ww(?:ii|i|1|2)|first world war|"
             r"second world war|civil war|industrial revolution|belle [e\u00e9]poque|edo period|ming dynasty|"
             r"qing dynasty|feudal japan|biblical|antiquity)(?:[- ](?:era|times|period))?")
PERIOD = re.compile(rf"\b(?:{CENTURY}|{DECADE}|{NAMED_ERA})\b|{YEAR}", re.I)
# A period with the words that tie it to a sentence ("in the early 1800s", "during the 1810s"), to cut it out whole.
PERIOD_PHRASE = re.compile(rf"(?:\b(?:in|during|from|of|around|circa|by)\s+)?(?:the\s+)?(?:{PERIOD.pattern})", re.I)
# Words a clause made only of a time and a place may hold besides capitalised names ("In December 1900", "Outer
# Hebrides", "Paris, 1812").
STAMP_WORDS = {'in', 'the', 'of', 'during', 'circa', 'c', 'around', 'at', 'near', 'and', 'early', 'late', 'mid'}
# Napoleon fix 2: a description that asks for an artwork gets that art's look, never "RAW photo, 35mm". Gillray's
# satirical prints could not appear, and Napoleon himself (PICTURE_RULES: a long-dead figure only as a classical
# oil painting) never did. Tried in this order; the first that names the description's subject decides.
ART_KINDS = (
    ('caricature', re.compile(r"\b(?:satirical|political)\s+(?:cartoons?|prints?|caricatures?|etchings?|engravings?|"
                              r"drawings?|sketch(?:es)?)\b|\bcaricatures?\b|\bcartoons?\b", re.I)),
    ('woodcut', re.compile(r"\bwood(?:cut|block|-block|engraving)s?\b", re.I)),
    ('engraving', re.compile(r"\b(?:engravings?|etchings?|lithographs?|mezzotints?|prints?)\b(?!\s+(?:shops?|press(?:es)?|"
                             r"makers?|sellers?|rooms?|works|window|stalls?|run|outs?)\b)(?!-)", re.I)),
    ('watercolour', re.compile(r"\bwatercolou?rs?\b", re.I)),
    ('painting', re.compile(r"\bpaintings?\b|\bpainted portraits?\b|\bportraits? in oils?\b|\boil on canvas\b|"
                            r"\bfrescos?\b|\bfrescoes\b", re.I)),
)
ART_LOOKS = {
    'painting': 'classical oil painting on canvas, old master style, visible brushstrokes, rich varnished colours, '
                'museum quality',
    'engraving': 'antique engraving, fine cross-hatched ink lines, hand-coloured, aged paper, museum print',
    'caricature': 'hand-coloured satirical caricature etching, exaggerated figures, bold ink lines, aged paper, '
                  'museum print',
    'woodcut': 'woodcut print, bold carved black lines, rough aged paper',
    'watercolour': 'watercolour painting, soft washes, visible paper texture, museum quality',
}
# What the checker is asked about an artwork ("an engraving of a ..."), instead of "a photo of a ...".
ART_ASK = {'painting': 'a painting of ', 'engraving': 'an engraving of ', 'caricature': 'a caricature of ',
           'woodcut': 'a woodcut of ', 'watercolour': 'a watercolour painting of '}
# Before an artwork's name, any of these makes it something in a photographed scene: "a museum visitor looking at
# an oil painting", "a print shop window full of caricatures", "a man holding an engraving".
IN_A_SCENE = re.compile(r"\b(?:at|in|on|of|with|beside|near|under|behind|from|into|onto|over|inside|through|by|"
                        r"holding|holds|looking|looks|viewing|admiring|studying|hanging|hangs|framed|shows?|showing|"
                        r"reads?|reading|carrying|carries|sells?|selling|buying|pinned|displayed|full)\b", re.I)
# The negative prompt for a batch with an artwork in it: NEGATIVE without the words that rule art out (it only
# acts when the painter's guidance is above 1).
ART_NEGATIVE = ('cgi, 3d render, plastic skin, text, letters, watermark, logo, signature, caption, deformed hands, '
                'extra fingers, extra limbs, blurry, low quality, oversaturated')
# Napoleon fix 3: is a painted sentence picture what its description asks for? The clip checker (fit.Matcher,
# SigLIP 2) is asked about the description's thing (picture_thing: "a photo of a bicorne hat"), without its
# period, light and framing, at the thumbnails' gate (thumbs.SCENE_FIT). Checked on 52 pictures painted by this
# Painter with sentence_prompt for 26 descriptions of the kinds PICTURE_RULES asks for (explainer, artworks and
# fear; 2 seeds each), judged by eye: the 42 right ones a median of 1.5, the 10 wrong ones (felt hats for a
# bicorne, no tailor measuring, no print shop, no caricature) a median of -7.4 and at most -3.6. At this gate with
# the close call below, 39 of the 42 right ones pass and none of the wrong ones; of the 21 descriptions painted
# right, 20 had a passing picture among their two (the miss: "a meal left half-eaten", -4.2 and -7.5). (Scripts
# and labels: the integration job's scratchpad, pictures/calibrate.py.)
SENTENCE_FIT = -2.5
# A picture under SENTENCE_FIT still passes as a close call: within SENTENCE_CLOSE of it and SENTENCE_MARGIN above
# every other description of the same batch (the checker is unsure of rare words, not of which sentence is which).
# It saved 3 right pictures above (-3.06 to -3.43). Closer than thumbs.SCENE_CLOSE (2.5): a chapter's other
# sentences are often about unrelated things, so beating them proves little. Run end to end on four descriptions,
# a beret-like cap for the bicorne (-4.77) and a tailor not measuring (-3.79) passed at 2.5; they fail at 1.0.
SENTENCE_CLOSE, SENTENCE_MARGIN = 1.0, 3.0
REPAINT_SEED = 7919  # Added to a picture's seed for its one repaint.
SAFE_SEED = 6151  # Added to a picture's seed when it is painted again as its concrete things (body_flags).
FEAR_ASK = 'a dark photo of a '  # As thumbs.FEAR_ASK: a night picture scores low on "a photo of a".
PHOTO_ASK = 'a photo of a '
EMPTY_MARGIN = 0.6  # As thumbs.EMPTY_MARGIN: a thing "with people in it" beats the empty one by this much.


def period_of(text: str) -> str:
    """The period a description names ("early 1800s", "1810s", "18th-century", "Victorian", "1803"), as it is
    written there, or '' when it names none (today, or no time at all)."""
    found = PERIOD.search(str(text or ''))
    return found.group(0).strip() if found else ''


def _clauses(text: str) -> list[str]:
    return [part.strip() for part in re.split(r'[,;:]', str(text or '')) if part.strip()]


def _is_stamp(clause: str) -> bool:
    """True for a clause that only says when and where: "December 1900", "Outer Hebrides", "In 1803"."""
    words = re.findall(r"[\w'\u00e9-]+", PERIOD.sub(' ', clause))
    return all(word[0].isupper() or word.lower() in STAMP_WORDS for word in words)


# A span of years, as a fact sheet writes the era of a story that runs over decades ("1897 to 1939"): a time, never a thing.
SPAN = re.compile(r"^\s*(?:from\s+)?(?:1[0-9]{3}|20[0-2][0-9])\s*(?:to|until|till|through|and|[-\u2013\u2014])\s*(?:1[0-9]{3}|20[0-2][0-9])\s*$", re.I)


def era_stamp(era: str) -> str:
    """The story's era as it stands before a picture's description: only its clauses that say when or where ("1897 to
    1939", "December 1900", "Victorian England"). A told story's fact sheet may add prose ("1897 to 1939, disappearance in
    July 1937"): stamped whole, every painting of the Earhart video (30 December 2026) was checked against "a dark photo of
    a to" and thrown out, and one photo stood on the screen for 66 seconds. An era that is all stamps, or has none, stays
    as it is written."""
    whole = ' '.join(str(era or '').split())
    clauses = _clauses(whole)
    parts = [part for part in clauses if SPAN.match(part) or _is_stamp(part)]
    return ', '.join(parts) if parts and len(parts) < len(clauses) else whole


def spans_years(era: str) -> bool:
    """True for an era that is a span of years ("1897 to 1939"): each scene of such a story says its own year."""
    return any(SPAN.match(part) for part in _clauses(era))


def art_kind(text: str, era: str = '', region: str = '') -> str:
    """'painting', 'engraving', 'caricature', 'woodcut' or 'watercolour' when the description asks for that
    artwork as its subject ("a classical oil painting of Napoleon...", "an 1803 satirical print by James Gillray
    showing..."); '' for a photograph, including one of a scene with an artwork in it ("a museum visitor looking
    at an oil painting", "a British print shop in the early 1800s").

    A fear story's era and region (put first by fearcheck.scene_safe) are skipped like any time and place: "North
    Atlantic, between the Azores and Portugal, a classical oil painting of ..." was painted and checked as a photo
    in the Mary Celeste rehearsal, because "between the Azores and Portugal" is not all names."""
    stamp = _stamps(era, region)
    for clause in _clauses(text):
        if clause.casefold() in stamp:
            continue
        found = [(match.start(), kind) for kind, pattern in ART_KINDS for match in [pattern.search(clause)] if match]
        if found:
            at, kind = min(found)
            return '' if IN_A_SCENE.search(clause[:at]) else kind
        if not _is_stamp(clause):
            return ''  # The subject's clause names no artwork: anything later is a thing in the photograph.
    return ''


def _stamps(era: str = '', region: str = '') -> set:
    """The story's era and region, whole and region part by part, as written in a description (casefolded)."""
    return {' '.join(part.split()).casefold()
            for part in [era, era_stamp(era), *_clauses(era), region, *str(region or '').split(',')] if part and part.strip()}


def _said_first(text: str, lead: str) -> bool:
    """True when lead (a period, an era) is among the first LEAD_WORDS words of text: "an 1810s Paris street",
    "December 1900, Outer Hebrides", "In the early 1800s, ..."."""
    text, lead = ' '.join(str(text).casefold().split()), ' '.join(str(lead).casefold().split())
    at = text.find(lead) if lead else -1
    return at >= 0 and len(re.findall(r"[\w'-]+", text[:at])) <= LEAD_WORDS


def time_and_place(description: str, era: str = '', region: str = '') -> str:
    """What goes before a description so the painter reads it first (Napoleon fix 1): the story's era and region
    (a fear plan's plan['era'] and plan['region']), or the period the description names itself, or ''. Nothing
    the description already starts with is said twice."""
    own, era, region = period_of(description), str(era or '').strip(), str(region or '').strip()
    # A description's own period wins, unless the era says it more fully ("1900" inside "December 1900").
    lead = era if era and (not own or own.casefold() in era.casefold()) else (own or era)
    if not lead or _said_first(description, lead):
        return ''
    # The region goes with the era, right after it (fearcheck.scene_safe has usually put both there already).
    if region and lead == era and region.casefold() not in str(description).casefold():
        return f'{lead}, {region}, '
    return f'{lead}, '


def sentence_prompt(description: str, *, style: str = '', genre: str = 'explainer', era: str = '',
                    region: str = '', kind: str | None = None, shot: int = 0, lamp: bool = True, avoid=()) -> str:
    """The whole prompt for one sentence picture, to be painted with look='' (Napoleon fixes 1 and 2):
    its era or period first, then the description, then either the video's picture style (style, e.g.
    autopilot.PICTURE_STYLE) and the genre's photo look (look_for), or, for a description that asks for an
    artwork (art_kind), that art's look alone. A description with no period and no artwork gets exactly what
    paint(f'{description}, {style}') always got. A fear photo is built by fear_prompt (shot, lamp and avoid are
    its)."""
    description = str(description or '').strip()
    kind = art_kind(description, era, region) if kind is None else kind
    if genre == 'fear':
        return fear_prompt(description, style=style, era=era, region=region, shot=shot, lamp=lamp, kind=kind,
                           avoid=avoid)
    text = time_and_place(description, era, region) + description
    if kind:
        return f'{text}, {ART_LOOKS[kind]}'
    text = f'{text}, {style}' if style else text
    look = look_for(genre)
    return f'{text}, {look}' if look else text


# ----- Fear photos: what must be true first, a motivated light, and all of it inside the painter's 77 tokens -----
# Measured on the Mary Celeste rehearsal (the integration job's scratchpad, integration/render): its 37 fear prompts
# ran to 83-102 CLIP tokens (median 89), so the painter never read the end of the look; the era and region came
# first (16 tokens), the style and the look after the description. "North Atlantic, between the Azores and Portugal"
# opened "a wooden sailing ship stranded on a coral reef off a tropical coast" (painted: a ship under sail) and
# "dock workers rolling barrels on an 1870s Genoa quay at dawn" (painted, under "night or dusk, one practical light
# source": a dark room of figures). A fear photo is now: its period (short), the description, the region only
# where the description names no place of its own, one motivated light where it names none (FEAR_LIGHTS, turned
# per shot so neighbouring pictures differ), FEAR_LOOK, then the video's style; whatever does not fit in
# CLIP_LIMIT is left out from the least needed (the style, the end of the look, the region), never the description.
CLIP_LIMIT = 77  # Tokens the painter's two CLIP text encoders read, with their start and end marks.
TOKENIZER_DIR = MODEL_DIR / 'tokenizer'
# Where the light comes from, for a description that says none. Never a lamp, a lantern or a candle: those are
# for one picture of a video at most (FEAR_LAMPS, as thumbs.one_light does for the thumbnails), and a small flame
# lights almost nothing. Moonlight is period-true for any era and stays dark. Painted for Dyatlov-style lines
# (scratchpad integration/fixes/imagegen): "a last pale glow low on the horizon" came out as a pretty pink
# sunset, "light falling in through a doorway" put a man in the doorway, and "one hard beam of cold light from
# the side" hung a light bulb in the tent; these did not.
FEAR_LIGHTS = {
    'outside': ('at night under a bright full moon, cold moonlight, black sky',
                'at night, deep blue darkness, faint cold starlight, black sky',
                'at night, cold moonlight from behind, black sky, rim light'),
    'inside': ('lit only by a hard shaft of cold moonlight through a small window, the rest black',
               'cold blue moonlight from outside, deep darkness',
               'lit only by a thin hard shaft of cold moonlight through a gap, the rest black'),
}
# A description that already names its light or its time of day keeps it.
LIGHT_SAID = re.compile(r"\b(?:night|nights|midnight|dusk|dawn|twilight|sunset|sunrise|daybreak|evening|moon\w*|"
                        r"starlight|lanterns?|lamps?|lamplight|candles?|candlelight|torch\w*|flashlights?|"
                        r"firelight|burning|flames?|bulbs?|beams?|glow\w*|lit|backlit|illuminated|"
                        r"searchlights?|headlights?|sunlight|sunlit|daylight|morning|afternoon|silhouetted)\b", re.I)
INSIDE = re.compile(r"\b(?:inside|interior|indoors|room|rooms|cabin|hold|forecastle|corridor|hallway|hall|office|"
                    r"courtroom|cellar|basement|attic|kitchen|bedroom|dormitory|morgue|chamber|ward|library|archive|"
                    r"barracks|hut|cottage|desk|table|shelf|drawer)\b", re.I)
# What the line says happened, said so the painter shows it: "a wooden sailing ship stranded on a coral reef" was
# painted as a ship afloat (Mary Celeste rehearsal, and again here), "a torn canvas tent half-buried in snow" as a
# whole new tent. Said first, right after the period, where the painter reads hardest.
STATE_CUES = (
    (re.compile(r"\b(?:stranded|aground|wrecked|shipwreck(?:ed)?|ran\s+onto|run\s+onto|grounded)\b.*\b(?:ship|boat|"
                r"vessel|brigantine|schooner|barque|steamer|yacht|hull)\b|\b(?:ship|boat|vessel|brigantine|schooner|"
                r"barque|steamer|yacht|hull)\b.*\b(?:stranded|aground|wrecked|ran\s+onto|run\s+onto|grounded)\b", re.I),
     'a wrecked ship lying heeled over on its side on the rocks, masts broken'),
    (re.compile(r"\b(?:half-buried|half\s+buried|buried)\b", re.I), 'mostly buried under drifted snow'),
    (re.compile(r"\b(?:torn|slit|slashed|ripped|cut\s+open)\b", re.I), 'ripped open, ragged torn edges'),
)
FEAR_LAMPS = 1  # Pictures of a video (paint_sentences' lamp_lit) whose description may light them with a lamp.
_LAMP_WORDS = r"(?:lanterns?|lamps?|candles?|lamplight|candlelight|lantern\s+light|lamp\s+light|candle\s+light)"
_LAMP_KIND = r"(?:(?:a|an|one|the|single|dim|warm|faint|flickering|swaying|hanging|oil|ship|ship's|kerosene|paraffin)\s+)*"
# A clause that only says a lamp lights the scene ("lantern light on the staves", "lit by a lamp", "one lantern"),
# and the same said at the end of a clause ("... store room lit by one lantern", "... by lamplight").
LAMP_CLAUSE = re.compile(rf"(?:(?:dimly\s+|softly\s+)?(?:lit|illuminated)\s+(?:by|with)\s+|by\s+|under\s+|in\s+)?"
                         rf"{_LAMP_KIND}{_LAMP_WORDS}(?:\s+(?:light|glow))?(?:\s+on\s+(?:the\s+)?[\w'-]+(?:\s+[\w'-]+)?)?",
                         re.I)
LAMP_TAIL = re.compile(rf"\s+(?:(?:dimly\s+|softly\s+)?(?:lit|illuminated)\s+(?:by|with)|by|under)\s+{_LAMP_KIND}"
                       rf"{_LAMP_WORDS}(?:\s+(?:light|glow))?\s*$", re.I)
# Words that tie a description to a place of its own, which the story's region must not contradict: a capitalised
# name after these ("in Genoa", "off Haiti") or before a place word ("Genoa quay", "New York harbour"), or a word
# that is a place of its own kind ("a coral reef off a tropical coast").
PLACE_NAME_BEFORE = re.compile(r"\b(?:in|at|off|near|outside|from|of|to)\s+((?:[A-Z][\w'-]+\s*)+)")
PLACE_NAME_AFTER = re.compile(r"((?:[A-Z][\w'-]+\s+)+)(?:quay|harbour|harbor|port|pier|docks?|street|streets|square|"
                              r"station|shipyard|courthouse|courtroom|city|town|village|hospital|morgue|church|cathedral|"
                              r"cemetery|prison|university|dormitory|airfield|airport)\b")
OWN_PLACE = re.compile(r"\b(?:reef|tropical|desert|jungle|harbou?r|quay|docks?|pier|shipyard|courtroom|courthouse)\b",
                       re.I)
MONTH_NAMES = {'january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october',
               'november', 'december'}


_tokenizer_lock = threading.Lock()
_tokenizer = None  # The painter's own CLIP tokenizer once loaded; False when it cannot be.


def _clip_tokenizer():
    global _tokenizer
    with _tokenizer_lock:
        if _tokenizer is None:
            try:
                if not (TOKENIZER_DIR / 'vocab.json').is_file():
                    raise FileNotFoundError(TOKENIZER_DIR)
                from transformers import CLIPTokenizer
                _tokenizer = CLIPTokenizer.from_pretrained(str(TOKENIZER_DIR), local_files_only=True)
                _tokenizer.model_max_length = 10 ** 6  # Only counted here: no warning for a prompt over CLIP_LIMIT.
            except Exception:  # noqa: BLE001 - without it the count is estimated, too high rather than too low
                log.info('The CLIP tokenizer could not be loaded; prompt lengths are estimated', exc_info=True)
                _tokenizer = False
        return _tokenizer or None


def estimated_tokens(text: str) -> int:
    """CLIP tokens of text with its start and end marks, estimated without the tokenizer and never too few: CLIP
    reads every digit as a token ("1959" is 4) and splits rare words and names into pieces ("Zolotaryov" is 5)."""
    count = 2
    for piece in re.findall(r"'(?:s|t|re|ve|m|ll|d)\b|[^\W\d_]+|\d|[^\w\s]", str(text or '')):
        count += 1 if len(piece) <= 3 or not piece[0].isalpha() else -(-len(piece) // 2)
    return count


def clip_tokens(text: str) -> int:
    """How many tokens the painter's text encoders read for text, with the start and end marks (CLIP_LIMIT at
    most are read): counted by the painter's own tokenizer, or estimated_tokens when it is not installed."""
    tokenizer = _clip_tokenizer()
    if tokenizer is not None:
        return len(tokenizer(str(text or ''), truncation=False).input_ids)
    return estimated_tokens(text)


def _ours(clause: str, era: str, region: str) -> bool:
    """True for a clause that only says the story's own time and place, as fearcheck.scene_safe (or the writer,
    as FEAR_PICTURE_RULES ask) puts them first: "December 1872", "North Atlantic", "1872 North Atlantic". A period
    of its own ("1885") or a place of its own ("Sverdlovsk") is not the story's and stays in the description."""
    folded = ' '.join(clause.split()).casefold()
    if not folded or folded in _stamps(era, region):
        return True
    if not _is_stamp(clause):
        return False
    known = set(re.findall(r"[\w'\u00e9-]+", f'{era} {region}'.casefold())) | MONTH_NAMES
    periods = [found.group(0).casefold() for found in PERIOD.finditer(clause)]
    if any(period not in str(era).casefold() for period in periods):
        return False
    words = re.findall(r"[\w'\u00e9-]+", PERIOD.sub(' ', clause))
    return all(word.casefold() in STAMP_WORDS or word.casefold() in known for word in words)


def own_place(text: str, region: str = '') -> bool:
    """True when a description names a place of its own that the story's region would contradict: a capitalised
    place that is not part of the region ("an 1870s Genoa quay", "a dormitory in Sverdlovsk") or a place of a kind
    the region is not ("a coral reef off a tropical coast")."""
    text = str(text or '')
    if OWN_PLACE.search(text):
        return True
    known = set(re.findall(r"[\w'\u00e9-]+", str(region or '').casefold())) | MONTH_NAMES
    for pattern in (PLACE_NAME_BEFORE, PLACE_NAME_AFTER):
        for found in pattern.finditer(text):
            names = [word for word in found.group(1).split() if word[:1].isupper()]
            if names and not all(name.casefold() in known for name in names):
                return True
    return False


def lit_by_lamp(description: str) -> bool:
    """True when a description lights its scene with a lamp, a lantern or a candle that is not its subject ("...
    stacked in a dim ship store room lit by one lantern", "..., lantern light on the staves")."""
    clauses = _clauses(description)
    return any(LAMP_CLAUSE.fullmatch(clause) for clause in clauses[1:]) or \
        any(LAMP_TAIL.search(clause) for clause in clauses)


def without_lamp(description: str) -> str:
    """The description with the lamp that only lights it left out (lit_by_lamp): the light is then chosen anew."""
    kept = []
    for position, clause in enumerate(_clauses(description)):
        if position and LAMP_CLAUSE.fullmatch(clause):
            continue
        clause = LAMP_TAIL.sub('', clause).strip()
        if clause:
            kept.append(clause)
    return ', '.join(kept)


def by_day(text: str, line: str = '', when: str = '', shot: int = 0) -> str:
    """The description of a picture of a told story, in daylight, unless the description, the sentence or its scene (when: "26
    December 1900, evening") says it is dark, or the description names a light of its own."""
    text = str(text or '')
    plain = re.sub(r'\bdark\s', '', text, flags=re.I)  # A dark rock or corridor is dark by day too.
    if not text.strip() or LIGHT_SAID.search(text) or AT_NIGHT.search(f'{plain} {line} {when}'):
        return text
    lights = DAY_LIGHTS['inside' if INSIDE.search(text) else 'outside']
    return f'{text.rstrip(" .,")}, {lights[shot % len(lights)]}'


def fear_light(text: str, shot: int = 0, avoid=()) -> str:
    """The light for a fear picture whose description names none (FEAR_LIGHTS, by shot), else ''. avoid (motifs
    the video has shown MOTIF_LIMIT times already) takes the light from MOTIF_LIGHTS instead: no moon."""
    if LIGHT_SAID.search(str(text or '')):
        return ''
    lights = (MOTIF_LIGHTS if avoid else FEAR_LIGHTS)['inside' if INSIDE.search(str(text or '')) else 'outside']
    return lights[shot % len(lights)]


# ----- One video's striking motifs (the owner's review of the 15:00 rehearsal, 2026-12-21) -----
# The Mary Celeste rehearsal showed a moon over the sea with a small boat in about 7 of its 38 pictures and a full
# moon in about 10: FEAR_LIGHTS lit every third outside picture with a full moon, and the writer asked for the lone
# boat again and again. A striking motif is shown MOTIF_LIMIT times a video at most (paint_sentences' motifs, shared
# by the chapters like lamp_lit); after that a picture gets another motivated light (MOTIF_LIGHTS: overcast dusk,
# fog, cold dawn, a small window) and, when the motif is its subject, another framing (MOTIF_FRAMINGS).
MOTIF_LIMIT = 3
MOTIFS = {
    # The moon seen in the sky. Inside, "a shaft of cold moonlight through a window" shows no moon: only the
    # moon itself counts there (motifs_in).
    'moon': re.compile(r"\b(?:full\s+moon|moon(?:s|light|lit|rise)?)\b", re.I),
    'lantern': re.compile(r"\b(?:lanterns?|lamps?|lamplight|candles?|candlelight)\b", re.I),
    'boat': re.compile(r"\b(?:row(?:ing)?\s*boats?|lifeboats?|yawls?|dinghy|dinghies|skiffs?|(?:lone|small|single|empty|"
                       r"open|tiny|little|one|ship's)\s+(?:[\w'-]+\s+)?boats?)\b", re.I),
    'silhouette': re.compile(r"\bsilhouett\w*", re.I),
}
MOON_DISC = re.compile(r"\b(?:full\s+moon|moon(?:s|rise)?)\b", re.I)
MOTIF_LIGHTS = {
    'outside': ('under a low overcast sky at dusk, last cold grey light', 'in cold grey dawn light, thin low mist',
                'at night in thick fog, one distant fog light'),
    'inside': ('dim grey light from one small window, the rest in deep shadow',
               'cold early dawn light seeping in, deep shadows'),
}
MOTIF_FRAMINGS = {'outside': ('close detail shot', 'wide establishing shot'),
                  'inside': ('close detail shot', 'interior view')}
# The moon said as the light of a description ("under a full moon", "in the moonlight", "moonlit"): left out once
# the moon was shown MOTIF_LIMIT times, so MOTIF_LIGHTS lights the picture instead.
MOON_SAID = re.compile(r"(?:\s*,\s*|\s+)?(?:(?:lit|bathed|silvered)\s+)?(?:by|under|in|beneath)\s+(?:the\s+|a\s+)?"
                       r"(?:(?:bright|pale|cold|full|silver|silvery|rising|low|white)\s+)*(?:moon(?:light)?)\b|"
                       r"\b(?:cold\s+|pale\s+|silver\s+)?moonlight\b|\bmoonlit\s+|\b(?:a\s+)?(?:bright\s+|pale\s+)?full\s+moon\b",
                       re.I)


def motifs_in(prompt: str, inside: bool = False) -> set[str]:
    """The striking motifs (MOTIFS) a prompt shows; inside a room only the moon itself counts as the moon."""
    found = {name for name, pattern in MOTIFS.items() if pattern.search(str(prompt or ''))}
    if inside and 'moon' in found and not MOON_DISC.search(str(prompt or '')):
        found.discard('moon')
    return found


def without_moon(description: str) -> str:
    """The description without the moon it is lit by (MOON_SAID): "a small boat on a dark sea under a full moon"
    -> "a small boat on a dark sea"."""
    text = MOON_SAID.sub(' ', str(description or ''))
    text = re.sub(r'\s+,', ',', re.sub(r',\s*,', ',', ' '.join(text.split())))
    return text.strip(' ,')


def motif_framing(text: str, avoid=(), shot: int = 0) -> str:
    """Another framing for a picture whose subject is a motif shown MOTIF_LIMIT times already, else ''."""
    if not avoid or not motifs_in(text, bool(INSIDE.search(str(text or '')))) & set(avoid):
        return ''
    framings = MOTIF_FRAMINGS['inside' if INSIDE.search(str(text or '')) else 'outside']
    return framings[shot % len(framings)]


# ----- What a painting must never look like (the owner's review of the 15:00 rehearsal, 2026-12-21) -----
# "The captain's and the crew's belongings" was painted as shapes under blankets on a floor that read as bodies.
# Every painting goes through archive.py's body labels (archive.BODY_LABELS: dead body, corpse, morgue...), by
# SigLIP as archive's own safety gate does. A painting is not a real photo: archive's margin rule against real-photo
# labels ("a photo of a forest") flagged 26 of the rehearsal's 36 paintings, so a painting is flagged on the body
# labels alone at BODY_FLOOR. Measured on those 36 paintings (CPU, wire/measure): the belongings picture scored -3.0
# ("a body in a morgue"), a plank on a deck -5.0, every other painting -8.6 or less.
BODY_FLOOR = -4.0
# A flagged painting is painted once more as the line's concrete things, with nothing lying under a cover, and the
# words that make a painter draw a lying figure in the negative prompt.
_COVERS = r"(?:blankets?|sheets?|shrouds?|tarpaulins?|tarps?|canvas|cloths?|sacking|rugs?|coats?)"
COVERED = re.compile(rf"(?:\s*,\s*|\s+)(?:(?:lying|laid|heaped|piled|spread|left|stacked)\s+)?(?:under|beneath|covered\s+"
                     rf"(?:by|with)|wrapped\s+in|draped\s+(?:with|in))\s+(?:[\w'-]+\s+){{0,3}}?{_COVERS}(?:\s+{_COVERS})*\b",
                     re.I)
SHAPES = re.compile(r"\b(?:dark\s+|still\s+|huddled\s+|lumpy\s+)*(?:shapes?|figures?|forms?|bundles?|heaps?|lumps?|"
                    r"outlines?|bodies|body|corpses?|remains)\b", re.I)
BELONGINGS = re.compile(r"\b(?:personal\s+)?(?:belongings|possessions|effects|things|kit|gear|luggage|baggage|"
                        r"clothes|clothing)\b", re.I)
SEA_WORDS = re.compile(r"\b(?:ship|ships|sea|deck|hold|cabin|forecastle|crew|captain|sailors?|mate|brig\w*|schooner|"
                       r"vessel|boat|harbou?r|ocean|atlantic|pacific)\b", re.I)
SNOW_WORDS = re.compile(r"\b(?:snow\w*|ski\w*|tent|hikers?|mountain\w*|slope|ice|frozen|winter)\b", re.I)
CONCRETE_THINGS = {'sea': 'wooden sea chests, folded wool coats, leather sea boots and a Bible',
                   'snow': 'canvas rucksacks, wooden skis, felt boots and folded wool jackets',
                   'land': 'a wooden trunk, folded coats, leather boots and a Bible'}
SAFE_NEGATIVE = 'person, people, body, corpse, lying figure, sleeping person, covered shapes, blankets'
# A period batch (a fear story before imagegen.RECENT_BEFORE) also rules out what gives today away: "a sounding rod
# was lying on the deck" showed a modern steel trawler behind it. Kept inside the painter's 77 tokens (negative_for).
PERIOD_NEGATIVE = 'modern ship, steel hull, engine, power lines, cars, asphalt road, plastic'
RECENT_NEGATIVE = 'smartphone, modern car, modern sportswear, plastic, LED lights'
# A painted picture without colour looks like an old photograph, and an old photograph is what a viewer takes for real. Three
# pictures of a told story came out black-and-white between coloured ones (25 Dec 2026): never, unless a description asks.
MONO_NEGATIVE = 'black and white, monochrome'
MONO_ASKED = re.compile(r'\b(?:black[- ]and[- ]white|monochrome|sepia)\b', re.I)


def concrete_text(description: str, region: str = '') -> str:
    """A description said as its concrete things, with nothing under a cover: "the crew's belongings under
    blankets on the forecastle floor" -> "the crew's wooden sea chests, folded wool coats, leather sea boots and a
    Bible on the forecastle floor, still life, objects only"."""
    text = COVERED.sub('', str(description or ''))
    setting = ('sea' if SEA_WORDS.search(f'{text} {region}') else 'snow' if SNOW_WORDS.search(f'{text} {region}')
               else 'land')
    things = CONCRETE_THINGS[setting]
    if BELONGINGS.search(text):
        text = BELONGINGS.sub(things, text, count=1)
        text = SHAPES.sub('', text)
    elif SHAPES.search(text):
        text = SHAPES.sub(things, text, count=1)
        text = SHAPES.sub('', text)
    text = re.sub(r'\s+,', ',', re.sub(r',\s*,', ',', ' '.join(text.split()))).strip(' ,')
    return f'{text}, still life, objects only' if text else f'{things}, still life, objects only'


def body_flags(matcher, pictures: list) -> list[bool]:
    """For each painted picture (PIL), True when it may read as a body: archive's body labels
    (archive.BODY_LABELS) at BODY_FLOOR or higher, one checker call. Raises when the checker fails."""
    import numpy as np
    import archive
    labels = list(archive.BODY_LABELS)
    if not pictures:
        return []
    table = np.asarray(matcher.logits(list(pictures), labels), np.float64).reshape(len(pictures), len(labels))
    return [bool(row.max() >= BODY_FLOOR) for row in table]


def negative_for(base: str, *extras: str) -> str:
    """base with as much of extras (each one's parts in order, the first extra before the next) as the painter's 77
    tokens leave room for."""
    parts = [(float('inf'), base)]
    for rank, extra in enumerate(extras):
        words = [part.strip() for part in str(extra or '').split(',') if part.strip()]
        parts += [(6.0 - rank - position / 100, part) for position, part in enumerate(words)]
    return fit_prompt(parts)


def period_negative(descriptions: list[str], era: str = '', genre: str = 'explainer') -> str:
    """What a fear batch set in the past must not show (PERIOD_NEGATIVE before PAST_BEFORE, RECENT_NEGATIVE up to
    RECENT_BEFORE), or '' for a story of today, an undated one, or another genre (whose prompts stay as they were)."""
    if genre != 'fear':
        return ''
    period = str(era or '').strip() or next((period_of(text) for text in descriptions if period_of(text)), '')
    if not period or not is_past(period, RECENT_BEFORE):
        return ''
    return PERIOD_NEGATIVE if is_past(period) else RECENT_NEGATIVE


def fit_prompt(parts: list[tuple[float, str]], limit: int = CLIP_LIMIT) -> str:
    """parts ((how much it is needed, text), in prompt order) joined with commas, leaving out the least needed
    (the last of equals first) until the painter reads all of it. A part needed at inf is never left out."""
    parts = [(need, text.strip(' ,')) for need, text in parts if text and text.strip(' ,')]
    while True:
        prompt = ', '.join(text for _, text in parts)
        optional = [index for index, (need, _) in enumerate(parts) if need != float('inf')]
        if not optional or clip_tokens(prompt) <= limit:
            return prompt
        least = min(optional, key=lambda index: (parts[index][0], -index))
        parts.pop(least)


def fear_prompt(description: str, *, style: str = '', era: str = '', region: str = '', shot: int = 0,
                lamp: bool = True, kind: str = '', avoid=()) -> str:
    """The prompt for one fear photo (see CLIP_LIMIT above): "{period}, {what happened (STATE_CUES)}, {description},
    {region}, {light}, {FEAR_LOOK}, {style}", cut to fit. lamp=False leaves out a lamp that only lights the scene (lit_by_lamp): a
    video's other pictures get another light (FEAR_LAMPS). An artwork (kind, art_kind) gets "{period},
    {description}, {region}, {its art look}", cut to fit the same way. avoid are the motifs (MOTIFS) the video has
    shown MOTIF_LIMIT times: a moon or lamp that only lights the scene is left out, the light is another
    (MOTIF_LIGHTS), and a motif that is the subject is framed otherwise (motif_framing), right after the period."""
    clauses = [clause for clause in _clauses(description) if not _ours(clause, era, region)]
    text = ', '.join(clauses)
    if kind:
        lead = time_and_place(text, era, '').strip(' ,')
        place = '' if not region or own_place(text, region) or region.casefold() in text.casefold() else region
        art = [part.strip() for part in ART_LOOKS[kind].split(',')]
        return fit_prompt([(float('inf'), lead), (float('inf'), text), (6.0, place)] +
                          [(8.0 - position / 100, part) for position, part in enumerate(art)])
    if (not lamp or 'lantern' in avoid) and lit_by_lamp(text):
        text = without_lamp(text)
    if 'moon' in avoid:
        text = without_moon(text) or text
    lead = time_and_place(text, era, '').strip(' ,')
    place = '' if not region or own_place(text, region) or region.casefold() in text.casefold() else region
    light = fear_light(text, shot, avoid)
    framing = motif_framing(text, avoid, shot)
    day = bool(DAY_LIT.search(text))
    look = [part.strip() for part in (DAY_LOOK if day else FEAR_LOOK).split(',')]
    styled = [part.strip() for part in str('' if day else style or '').split(',')]  # The style asks for the dark.
    buried = 'snow' in text.casefold()
    cues = [cue for pattern, cue in STATE_CUES if pattern.search(text) and (buried or 'snow' not in cue)]
    parts = [(float('inf'), lead), (9.5, framing)] + [(10.0 - number / 100, cue) for number, cue in enumerate(cues)]
    parts += [(float('inf'), text), (6.0, place), (9.0, light)]
    # The look's contrast and lit subject (FEAR_LOOK_CORE) before the region; its finish after.
    parts += [((8.0 if position < FEAR_LOOK_CORE else 4.0) - position / 100, part) for position, part in enumerate(look)]
    parts += [(2.0 - position / 100, part) for position, part in enumerate(styled)]
    return fit_prompt(parts)


# A description's thing is read the way thumbs.scene_thing and thumbs.fear_thing read a thumbnail scene. Their
# rules are copied here, not imported: thumbs is a large module that imports this one and is often being changed.
# The words of a clause that say only how it looks ("dramatic side light", "plain dark background"); the words
# that end a thing; the words before it; and the words that describe it too loosely to check ("old", "black").
THING_LOOK = re.compile(r'\b(?:light|lighting|background|space|shadows?|focus|bokeh|blurred|blurry|close-?up|shot|'
                        r'photo|photograph|depth|backdrop|vignette|framing|composition)\b', re.I)
THING_END = re.compile(r'\s(?:on|in|at|against|resting|rests|lying|lies|standing|stands|sitting|sits|under|beside|next|'
                       r'near|over|with|inside|from|by|atop|hanging|leaning|placed|set|propped|floating|surrounded|'
                       r'and|holding|wearing|seen)\s')
THING_LEAD = re.compile(r'^(?:(?:a|an|the|one|single|lone|pair of|two|three|some)\s+)+')
LOOSE = {'small', 'large', 'big', 'tall', 'old', 'new', 'single', 'lone', 'dark', 'black', 'white', 'worn', 'vintage',
         'antique', 'tiny', 'huge', 'giant', 'heavy', 'simple', 'plain', 'shiny', 'dusty', 'battered', 'stack', 'pile',
         'empty', 'deserted', 'abandoned'}
# How a clause is lit, at its end: "... lit by a single candle", "... under one hard light", "... in deep shadow".
LIT_BY = re.compile(r"\s+(?:(?:dimly\s+|softly\s+)?(?:lit|illuminated|backlit|glowing)\s+(?:by|from|with|in|under)\b|"
                    r"(?:under|in|with|against|beneath|by)\s+(?:(?:a|an|one|the|single|soft|hard|dim|harsh|warm|cold|"
                    r"cool|pale|deep|faint|low)\s+)*(?:[\w-]+\s+)?(?:light|lamp|lamplight|lighting|shadows?|background|"
                    r"darkness|moonlight|candlelight|glow)\b).*$", re.I)
# Subjects that are people: the checker is asked about the person's whole clause (_thing_words).
PEOPLE = {'man', 'men', 'woman', 'women', 'person', 'people', 'boy', 'boys', 'girl', 'girls', 'child', 'children',
          'crowd', 'group', 'family', 'couple', 'soldier', 'soldiers', 'officer', 'officers', 'general', 'generals',
          'king', 'queen', 'emperor', 'empress', 'doctor', 'doctors', 'nurse', 'surgeon', 'tailor', 'merchant',
          'merchants', 'worker', 'workers', 'farmer', 'farmers', 'sailor', 'sailors', 'captain', 'priest', 'monk',
          'teacher', 'student', 'students', 'scientist', 'scientists', 'clerk', 'clerks', 'guard', 'guards',
          'detective', 'policeman', 'police', 'keeper', 'figure', 'figures', 'traveller', 'travelers', 'traveler',
          'travellers', 'villagers', 'courtiers', 'servant', 'servants', 'artist', 'cartoonist', 'engraver',
          'shopkeeper', 'customers', 'customer', 'reader', 'writer', 'historian', 'journalist', 'investor', 'trader',
          'baby', 'toddler', 'gentleman', 'gentlemen', 'lady', 'ladies', 'mother', 'father', 'grenadier',
          'grenadiers', 'cavalry', 'troops', 'army', 'crew', 'hands', 'hand'}
PLACE_LEAD = re.compile(r'^(?:inside|in|at|on|by|near|under|within|outside)\s+(?:of\s+)?', re.I)
# What an artwork shows starts after these words: "a classical oil painting of Napoleon crossing the Alps".
ART_SUBJECT = re.compile(r"\b(?:of|showing|depicting|portraying)\s+", re.I)
LEAD_WORDS = 3  # A period or era this near the start of a description is already read first.


def _thing_words(text: str, era: str = '', region: str = '') -> str:
    """The thing of a description, plainly: "a black bicorne hat on a wooden desk lit by a candle, 1800s" ->
    "bicorne hat". Its time and place, light and framing are left out, then everything after where it is.

    A person is not a thing the checker can see alone ("a photo of a doctor" scored -9 on a right picture of
    a doctor writing by lamplight): when the subject is one (PEOPLE), its whole clause is asked, so what the
    person does is checked too ("doctor in a frock coat writing in a ledger")."""
    stamp = {part.strip().casefold() for part in [era, *str(region or '').split(',')] if part and part.strip()}
    clauses = [LIT_BY.sub('', clause) for clause in _clauses(text)
               if clause.casefold() not in stamp and not _is_stamp(clause)]
    clauses = [PLACE_LEAD.sub('', clause) for clause in clauses if clause and not THING_LOOK.search(clause)]
    words = ' ' + re.sub(r'\s+', ' ', re.sub(r"[^\w\s'-]", ' ', PERIOD_PHRASE.sub(' ', ' '.join(clauses)).lower())).strip() + ' '
    end = THING_END.search(words)
    kept = THING_LEAD.sub('', (words[:end.start()] if end else words).strip()).split()
    kept = [word for word in kept if word not in LOOSE]
    while kept and kept[0] == 'of':  # "a tall stack of gold coins" -> "gold coins"
        kept = kept[1:]
    if clauses and PEOPLE & set(kept):
        first = ' '.join(re.sub(r"[^\w\s'-]", ' ', PERIOD_PHRASE.sub(' ', clauses[0])).lower().split())
        return ' '.join(THING_LEAD.sub('', first).split())
    return ' '.join(kept)


# A fear picture's thing (Mary Celeste rehearsal). _thing_words joined every clause and cut at the first "on",
# "in" or "and", so it asked about "torn canvas sails half", "sailors' sea chests folded wool coats" and "wooden
# sailing ship stranded" (the reef, which was what the sentence said, was never checked: a ship under sail passed),
# and the light of "moonlight on a calm black sea" became the thing. fear_thing_words reads the first clause that
# says what is shown, keeps a state or an action with where it happens ("ship stranded on a coral reef"), and
# keeps what a light falls on.
FRAMING = re.compile(r"^(?:(?:a|an|the)\s+)?(?:(?:extreme\s+)?close(?:-?up)?|wide|aerial|low-angle|high-angle|distant|"
                     r"detail)?\s*(?:view|shot|photo|photograph|close-?up|detail)\s+of\s+", re.I)
# Groups of people a fear story shows (searches, expeditions): asked with their whole clause, as PEOPLE are.
FEAR_PEOPLE = {'party', 'hikers', 'hiker', 'skiers', 'skier', 'climbers', 'mountaineers', 'searchers', 'rescuers',
               'investigators', 'expedition', 'team', 'dockworkers', 'pilots', 'pilot', 'searcher', 'rescuer',
               'investigator', 'volunteers', 'villagers', 'students'}
# The thing a description names is a state or an action when it ends in one of these, or a past or present
# participle ("stranded", "drifting"): where it happens is then part of what must be shown.
# A state of the thing alone ("a logbook open", "a door ajar") keeps no place: it is not one of these.
STATES = {'buried', 'half-buried', 'frozen', 'sunk', 'aground', 'adrift', 'afloat', 'wrecked', 'stranded', 'abandoned',
          'scattered'}
LIGHT_HEADS = {'moonlight', 'lamplight', 'candlelight', 'light', 'glow', 'sunlight', 'torchlight', 'starlight', 'beam',
               'beams', 'shaft', 'reflection', 'shadow', 'shadows', 'silhouette', 'silhouettes', 'mist', 'fog'}
NOT_A_PARTICIPLE = {'building', 'ceiling', 'clothing', 'painting', 'railing', 'rigging', 'string', 'evening',
                    'morning', 'opening', 'landing', 'clearing', 'bedding', 'covering', 'hundred', 'shred', 'steed',
                    'thing', 'nothing', 'something', 'spring', 'swing', 'sling', 'awning', 'sledge'}
# How a fear clause is lit, at its end, more loosely than LIT_BY: "... in grey morning light" and "... by the
# light of one window" go.
FEAR_LIT = re.compile(r"\s+(?:(?:dimly\s+|softly\s+|brightly\s+)?(?:lit|illuminated|backlit)\s+(?:by|from|with|in|under)|"
                      r"in|under|by|with|against|beneath)\s+(?:[\w'-]+\s+){0,3}(?:light|lighting|lamplight|moonlight|"
                      r"candlelight|glow|darkness|shadows?|gloom)\b.*$", re.I)
HEDGES = {'half', 'partly', 'partially', 'still', 'slightly', 'almost', 'nearly', 'barely', 'once'}
STATE_REACH = 6  # Words of where a state happens that are kept at most ("on a coral reef").
# Where a state happens ends at the next of these, as at a word that ends a thing (THING_END).
REACH_END = {'off', 'across', 'towards', 'toward', 'into', 'onto', 'through', 'along', 'behind', 'below', 'above',
             'beyond', 'around', 'past', 'of', 'while', 'as', 'after', 'before', 'during'}


def _state(word: str) -> bool:
    word = word.lower()
    return word in STATES or (word not in NOT_A_PARTICIPLE and len(word) > 4 and word.endswith(('ed', 'ing')))


def fear_thing_words(text: str, era: str = '', region: str = '') -> str:
    """The thing of a fear description, plainly: "December 1872, North Atlantic, a wooden sailing ship stranded on
    a coral reef off a tropical coast at dusk, waves breaking" -> "wooden sailing ship stranded on a coral reef off
    a tropical coast"; "torn canvas sails half set on wooden masts" -> "torn canvas sails"; "moonlight on a calm
    black sea" -> "moonlight on a calm sea". People are asked with their whole clause (PEOPLE, FEAR_PEOPLE)."""
    clauses = [FEAR_LIT.sub('', LIT_BY.sub('', clause)) for clause in _clauses(text)
               if not _ours(clause, era, region) and not _is_stamp(clause)]
    clauses = [FRAMING.sub('', PLACE_LEAD.sub('', clause)).strip() for clause in clauses
               if clause and not THING_LOOK.search(clause)]
    clauses = [clause for clause in clauses if clause]
    if not clauses:
        return ''
    first = re.sub(r'\bside by side\b', ' ', clauses[0], flags=re.I)
    first = re.sub(rf"\b(?:an?\s+)?(?:{PERIOD_PHRASE.pattern})", ' ', first, flags=re.I)
    # A loose word is left out only when it is not part of a name ("New York harbour").
    words = [word.lower() if word.islower() or word.lower() not in LOOSE else word
             for word in re.sub(r"[^\w\s'-]", ' ', first).split()]
    if not words:
        return ''
    padded = ' ' + ' '.join(words) + ' '
    end = THING_END.search(padded)
    head = (padded[:end.start()] if end else padded).split()
    head = THING_LEAD.sub('', ' '.join(head)).split()
    if (PEOPLE | FEAR_PEOPLE) & set(head):
        return THING_LEAD.sub('', ' '.join(words).lower())
    while head and head[-1] in HEDGES:
        head.pop()
    if end and head and (_state(head[-1]) or head[0] in LIGHT_HEADS):
        # Where the state or the light is: up to the next word that ends a thing, STATE_REACH words at most.
        rest = padded[end.start():].split()
        reach = [rest[0]]
        for word in rest[1:STATE_REACH + 1]:
            if THING_END.fullmatch(f' {word} ') or word in REACH_END:
                break
            reach.append(word)
        while reach and reach[-1] in {'a', 'an', 'the', 'of', 'off', 'to', 'into'}:
            reach.pop()
        if len(reach) > 1:
            head += reach
    head = [word for word in head if word not in LOOSE]
    while head and head[0] == 'of':
        head = head[1:]
    return ' '.join(head).lower()


def picture_thing(description: str, *, genre: str = 'explainer', era: str = '', region: str = '',
                  kind: str | None = None) -> str:
    """What a sentence picture is checked against: its description's thing, without its period, place, light
    and framing ("a photo of a tailor measuring a short man"). An artwork is asked about what it shows ("a
    painting of napoleon crossing the alps"); a fear picture as "a dark photo of a ..." (FEAR_ASK), its thing read
    by fear_thing_words. '' when the description says nothing checkable."""
    text = str(description or '')
    kind = art_kind(text, era, region) if kind is None else kind
    if genre == 'fear' and not kind:
        body = fear_thing_words(text, era, region)
        return (PHOTO_ASK if DAY_LIT.search(text) else FEAR_ASK) + body if body else ''
    if kind:
        # What the artwork shows: the words after "of" / "showing" that follow the artwork's own name.
        art = min((found for _, pattern in ART_KINDS for found in [pattern.search(text)] if found),
                  key=lambda found: found.start())
        subject = ART_SUBJECT.search(text, art.end())
        if subject:
            text = text[subject.end():]
    body = _thing_words(text, era, region)
    if not body:
        return ''
    if kind:
        return ART_ASK[kind] + body
    return (FEAR_ASK if genre == 'fear' else PHOTO_ASK) + body


NAMED_PLACE = re.compile(r"\s*\b(?:of|on|at|in|near|off)\s+(?:the\s+)?(?:[A-Z][\w'\u2019-]*(?:\s+(?=[A-Z]))?)+")


def whole_ask(description: str, era: str = '', region: str = '') -> str:
    """A fear description as the checker is asked for all of it: "December 1900, a big block of stone lying on a concrete
    path, pale daylight" -> "a photo of a big block of stone lying on a concrete path". The short thing of picture_thing ("a
    block of stone") says too little for a plain object: a chapter lost five good paintings to it, and one picture stood on
    the screen for 34 seconds. Without the date, the light and the names of places, which the checker does not know."""
    text = NO_WRITING_ASKED.sub('', str(description or ''))
    for light in (*DAY_LIGHTS['inside'], *DAY_LIGHTS['outside']):  # by_day's own words.
        text = text.replace(f', {light}', '')
    clauses = [FEAR_LIT.sub('', LIT_BY.sub('', clause)) for clause in _clauses(text)
               if not _ours(clause, era, region) and not _is_stamp(clause)]
    clauses = [' '.join(NAMED_PLACE.sub('', FRAMING.sub('', clause)).split()) for clause in clauses if clause and not THING_LOOK.search(clause)]
    clauses = [clause for turn, clause in enumerate(clauses) if len(clause.split()) > 1 and not (turn and LIGHT_SAID.search(clause))]
    words = ', '.join(clauses[:2]).split()[:WHOLE_WORDS]
    if len(words) < 4:
        return ''
    return (PHOTO_ASK if DAY_LIT.search(str(description)) else FEAR_ASK).removesuffix('a ') + ' '.join(words)


WHOLE_WORDS = 16


def check_pictures(matcher, pictures: list, things: list[str]) -> list[dict]:
    """For each picture (PIL, or None when it was not painted), does it show its own thing? One checker call.

    Returns [{'score', 'fits', 'close_call'}] in order. A thing of '' cannot be checked and always fits; a None
    picture never does. Raises when the checker fails (the caller then keeps the pictures unchecked)."""
    asked = list(dict.fromkeys(thing for thing in things if thing))
    rows = [index for index, picture in enumerate(pictures) if picture is not None and things[index]]
    table = []
    if rows and asked:
        import numpy as np
        table = np.asarray(matcher.logits([pictures[index] for index in rows], asked), np.float64)
    out = []
    for index, (picture, thing) in enumerate(zip(pictures, things)):
        if picture is None:
            out.append({'score': None, 'fits': False, 'close_call': False})
            continue
        if not thing:
            out.append({'score': None, 'fits': True, 'close_call': False})
            continue
        row = table[rows.index(index)]
        own = float(row[asked.index(thing)])
        others = [float(row[column]) for column, text in enumerate(asked) if text != thing]
        close = own < SENTENCE_FIT and bool(others) and own >= SENTENCE_FIT - SENTENCE_CLOSE \
            and own >= max(others) + SENTENCE_MARGIN
        out.append({'score': round(own, 3), 'fits': own >= SENTENCE_FIT or close, 'close_call': close})
    return out


def repaint_text(description: str, thing: str) -> str:
    """The second try at a description whose picture showed something else: its thing said first (as
    thumbs.repaint_prompt does), then the description; an artwork's thing keeps its art words ("a painting of
    ..."). sentence_prompt still puts the era before both."""
    thing, description = str(thing or '').strip(), str(description or '').strip()
    for ask in (FEAR_ASK, PHOTO_ASK):
        if thing.startswith(ask):
            thing = thing[len(ask):]
            break
    return f'{thing}, {description}' if thing else description


# ----- The picture says what the sentence says -----
# The first real video said "One end had collapsed under the snow" over a tent standing whole with people in it, and
# "found the tent empty" over a man at the tent. When a sentence states what a thing was like and the picture's
# description names that thing without its state, the state is added (match_state).
SAID_EMPTY = re.compile(r"\b(?:empty|abandoned|deserted|unmanned|unoccupied|nobody|no[- ]one|(?:not|n't) a soul)\b", re.I)
STATE_WORDS = {'collapsed': ('collapsed',), 'torn': ('torn', 'ripped'), 'cut open': ('cut open', 'slashed', 'slit'),
          'burned out': ('burned down', 'burned out', 'burnt out', 'gutted'), 'capsized': ('capsized', 'overturned'),
          'buried in snow': ('buried under the snow', 'buried in the snow', 'buried in snow'),
          'broken': ('broken', 'smashed', 'shattered'), 'locked shut': ('locked', 'bolted', 'padlocked'),
          'unlit': ('unlit', 'gone out', 'burned out itself')}
STATE_NEAR = 6  # Words between a thing and its state.
NOT_SO = re.compile(r"\b(?:not|never|nothing|if|whether|might|may|could|would|should)\b|n't\b", re.I)
SMALL_WORDS = frozenset('''the and was were had has have been being that this their there then with from into under over
    inside outside only just still when where which found some said later before after even also they them his her its
    one end side part snow night'''.split())
ANYONE = re.compile(r'\b(?:man|men|woman|women|person|people|figures?|silhouettes?|hikers?|searchers?|keepers?|sailors?|'
                    r'crew|soldiers?|police(?:man|men)?|officers?|students?|hands?|gloved|someone|host)\b', re.I)


def _things_near(line: str, start: int, end: int, scene: str) -> list[str]:
    """The words of a sentence within STATE_NEAR of line[start:end] that the picture's description also has."""
    before = re.findall(r"[a-z]{3,}", line[:start].lower())[-STATE_NEAR:]
    after = re.findall(r"[a-z]{3,}", line[end:].lower())[:2]
    seen = set(re.findall(r"[a-z]{3,}", scene.lower()))
    return [word for word in [*reversed(before), *after] if word in seen and word not in SMALL_WORDS]


def said_empty(line: str, scene: str) -> bool:
    """Does the sentence say, as a fact, that a thing its picture shows was empty or had nobody in it?"""
    line = str(line or '')
    if line.rstrip().endswith('?'):
        return False
    return any(not NOT_SO.search(' '.join(line[:hit.start()].split()[-3:]))
               and _things_near(line, hit.start(), hit.end(), str(scene or '')) for hit in SAID_EMPTY.finditer(line))


def match_state(line: str, scene: str) -> str:
    """The picture's description with the state its sentence gives the thing it shows ("One tent wall was torn" over
    "a canvas tent on a slope" adds "the tent torn"), and "with nobody there" where the sentence says a place was
    empty. Unchanged when the description already says it, for questions, negations and guesses."""
    line, scene = str(line or ''), str(scene or '')
    if not scene.strip() or line.rstrip().endswith('?'):
        return scene
    extra = []
    for state, said in STATE_WORDS.items():
        for hit in re.finditer(r'\b(?:' + '|'.join(re.escape(text) for text in said) + r')\b', line, re.I):
            if NOT_SO.search(' '.join(line[:hit.start()].split()[-3:])):
                continue
            things = _things_near(line, hit.start(), hit.end(), scene)
            if things and not re.search('|'.join(re.escape(text) for text in (*said, state)), scene, re.I):
                extra.append(f'the {things[0]} {state}')
            break
    if said_empty(line, scene) and not SAID_EMPTY.search(scene) and not ANYONE.search(scene):
        extra.append('empty, with nobody there')
    return ', '.join([scene.rstrip(' .,'), *extra[:2]]) if extra else scene


# ----- What a fear painting may not show (the first real video, Dyatlov Pass, judged by eye) -----
# Words added to a description do not change what this painter draws: "a canvas tent, the tent collapsed" and "a heap of
# collapsed tent canvas" were both whole tents (5 of 5), "a bare mountain, the hills low, smooth and rounded" was a
# jagged range (3 of 3). Another noun does (6 of 6), so fear_scene changes the noun. picture_faults then looks at what was
# painted. Its scores were measured on that video's 113 pictures and about 100 other paintings, raw and as shown.
TENT = re.compile(r'\btents?\b', re.I)
FALLEN = re.compile(r'\b(?:collapsed|flattened|caved in|fallen in|blown down)\b', re.I)
SNOWY = re.compile(r'\b(?:snow\w*|ice|icy|frost\w*|frozen|winter|blizzard|december|january|february)\b', re.I)
FLAT_TENT = 'flattened dark canvas lying {} on a bare slope, one bent pole showing'
HIGH_GROUND = re.compile(r"\b(?:(?:jagged|rocky|high|steep|towering|sharp|snow-?capped|snow-?covered|snowy)\s+)*"
                         r"(?:mountain\s+(?:range|peak|top|summit)|mountain|peak|summit)(s?)\b(\s+(?:slope|side|pass|ridge)s?\b)?"
                         r"(?!\s+(?:hut|rescue|guide|lodge|cabin|road|track|trail|stream|river|lake|village|forest|station|boots?|gear|"
                         r"climbers?|hare|goat)s?\b)", re.I)
# A painted front page has a nonsense masthead, also "with no readable writing" (4 of 4); a tied bundle has none (0 of 3).
NEWSPAPER = re.compile(r"\b(?:(?:an?|the)\s+)?(?:(?:old|yellowed|folded|local|faded|torn|vintage)\s+)*newspapers?\b"
                       r"(?:\s+(?:front\s+pages?|pages?|headlines?|clippings?|articles?)\b)?", re.I)
PAPERS = 'a bundle of old folded papers tied with string'
NOBODY_THERE = re.compile(r'\b(?:nobody|no[- ]one|no (?:people|men|women)|without (?:people|anyone))\b', re.I)
WHOLE_TENT, WHOLE_TENT_FLOOR = 'a tent standing upright', -6.5  # 22 tents seen from outside -4.6 and up; flat canvas -8.5 and down.
PEAKS = (('jagged rocky alpine mountain peaks', -9.3), ('a snowy mountain range', -2.3))  # Alpine ones pass one of the two.
# Letters on a thing: the "KOOAT" box -1.6, blank boxes -5.1 and down; stamped crates -1.8 and -3.9, a plain one -5.7; written
# shop fronts -5.9 and -6.1, plain ones -6.8 and down. A small label on a bottle or a book spine is not found.
LETTERS = (('a box with printed letters on it', -4.8), ('letters stamped on a wooden crate', -4.2), ('printed letters on a building', -6.4))
WRITTEN = re.compile(r'\b(?:newspapers?|headlines?|signs?|signposts?|letters?|notes?|documents?|posters?|diar(?:y|ies)|telegrams?|'
                     r'books?|logbooks?|pages?|maps?|labels?|inscriptions?|plaques?|gravestones?|headstones?|reports?|paperwork)\b', re.I)
BLANK = 'a plain grey wall'  # A checker that says yes to everything says yes to this too: then nothing is a fault.
BLACK_FLOOR = 12.0  # Mean brightness (0-255) of a painting nobody can see anything in (mixer.LUMA_FLOOR).
# The keepers' fire was out and the painter lit it (4 of 6 cold fireplaces burned); no flag flew and it hung one up. The score of
# flames in 6 burning ones was -9.5 and up, in 4 cold ones -10.3 and down; of a flag -2.6, on a bare pole -6.5.
BURNING, BURNING_FLOOR = 'flames', -9.9
FLAG, FLAG_FLOOR = 'a flag', -4.5
HEARTH = re.compile(r'\b(?:fireplaces?|hearths?|fire\s*grates?|grates?|stoves?)\b', re.I)
FIRE_OUT = re.compile(r'\b(?:cold|empty|unlit|dead|out|ash(?:es)?|unused|derelict|no fire)\b', re.I)
COLD_HEARTH = 'an empty derelict stone fireplace seen close, dust on the hearth'
NO_FLAG = re.compile(r'\b(?:(?:an?|the)\s+)?(?:(?:empty|bare|old|lone|tall)\s+)*(?:empty|bare)\s+(?:(?:old|lone|tall)\s+)*flag\s?(?:pole|staff|mast)s?\b(?:\s+with no flag\b)?', re.I)
BARE_POLE = 'a tall bare wooden pole with one slack rope on a grassy hill'
# Before electric light a lamp burns oil; before OLD_CLOTHES people wear the wool the painter otherwise forgets.
# "An old school slate with chalk marks" was painted as a stone slab in a yard, a page of chalk on a slate as a night sky with a moon, sea boots
# on a stone floor as three boots by the sea, and the small relief ship of a lighthouse as a liner (26 December 2026).
SLATE = re.compile(r"\b(?:(an?|the) )?(?:(?:old|small|dark|plain|black|grey|gray|school|writing|children's|child's) )*slate\b(?! (?:roof|tile|quarr|cliff|grey|gray|blue|sky|rock)\w*)", re.I)
CHALKED = re.compile(r'\b(?:chalk\w*|handwriting|written|writing|school)\b', re.I)
FRAMED_SLATE = 'a small old school blackboard in a plain wooden frame'
SEA_BOOTS = re.compile(r'\b(?:(old|worn|wet) )?(?:leather )?sea ?boots\b', re.I)
STEAMER = re.compile(r'\b(?:an?|the) (?:(?:small|old|little|lone) )*(?:steam ?ship|steamer)\b', re.I)
BIG_SHIP = re.compile(r'\b(?:big|large|huge|great|giant|liner|passengers?|ocean|transatlantic|crowded|war ?ship|battleship|troop\w*|cruise|decks?|cabins?|sinking|titanic)\b', re.I)
SMALL_STEAMER = 'one small old steam tug alone, one tall funnel and two masts,'
PEN = re.compile(r'\b(?:an?|the|his|her) (?:old |fountain |ink )*pen\b(?! ?knife)', re.I)
WRITES = re.compile(r'\b(?:writ(?:es?|ing|ten)|letters?|paper|pages?|notebook|log ?book|diary|sign(?:s|ing)?|hands?|ink)\b', re.I)
DIP_PEN = 'an old wooden dip pen with a steel nib, an ink bottle beside it,'  # A ballpoint wrote a letter of 1900.
PEN_AGE = 1940
# "A dark hallway with a closed wooden door" of 1900 was painted as a modern one, with a light switch beside the door, every time.
_HALL = r'(?:hallway|corridor|passage(?:way)?|hall)\b'
_SHUT = r'\b(?:closed|shut|locked) (?:[\w-]+ ){0,3}door\b'
SHUT_DOOR = re.compile(rf'\b(?:(?:an?|the|one) )?(?:[\w-]+ ){{0,3}}(?:{_HALL}[^,.;]*?{_SHUT}|(?:closed|shut|locked) (?:[\w-]+ ){{0,3}}door\b[^,.;]*?\b{_HALL})[^,.;]*', re.I)
GREAT_HOUSE = re.compile(r'\b(?:hotels?|mansion|manor|palace|castle|hospital|asylum|school|prison|jail|ship|boat|church|apartments?|offices?|station|theat(?:re|er))\b', re.I)
OLD_DOOR = 'a closed old cottage door of dark wood seen straight on from inside, rough white plaster walls, candlelight'
NO_SWITCHES = 1920
OLD_LAMP = re.compile(r'\b(an?|the)\s+(?:old\s+)?(?:(?:desk|table)\s+)?lamp\b(?!\s*(?:post|room|house|oil))', re.I)
OIL_LAMP = r'\1 brass oil lamp with a glass chimney'
OLD_CLOTHES = 1935
# "One airman in a 1943 flight suit" was painted as a soldier of today, with a combat helmet and a rucksack, on the main thumbnail (29 December 2026).
FLYING_CLOTHES = (1915, 1956)
FLIGHT_SUIT = re.compile(r"\b(?:an? |his |their |the )?(?:(?:19\d\d|old|worn|dusty|1940s) )*(?:flight|flying|aviator'?s?|pilot'?s?) (?:suits?|gear|overalls?|uniforms?|clothes|clothing)\b", re.I)
AIRMAN = re.compile(r"\b(?:airm[ae]n|aviators?|crewm[ae]n|pilots?|flight engineers?|navigators?|gunners?)\b(?!['\u2019])", re.I)
FLYING_JACKET = 'a brown leather flying jacket with a sheepskin collar, loose khaki trousers and a soft cloth cap'
DRESSED = re.compile(r"\b(?:coats?|dress(?:es|ed)?|uniforms?|shawls?|clothes|clothing|wearing|jackets?|caps?|hats?|suits?|oilskins?|jerseys?|robes?)\b", re.I)
SOMEBODY = re.compile(r'\b(?:men|man|women|woman|people|sailors?|keepers?|villagers?|fishermen|fisherman|crew|searchers?|islanders|workers)\b(?!\')', re.I)
FAULT_CURES = {'a fire burning': 'bare cold stone, nothing burning', 'a flag flying': 'nothing on the pole', 'a tent standing whole': '', 'alpine peaks': 'low rounded horizon', 'writing': 'bare blank surfaces',
               'modern puffer jackets': 'heavy old wool coats', 'nearly black': 'clearly lit by cold grey light',
               'a clear face': 'everyone seen from behind, their backs to the camera',
               'no colour': 'a colour photograph, muted natural colours',
               'too dark to see': 'clearly lit by cold grey light'}
# The negative prompt (MONO_NEGATIVE) still let one grey kitchen through. Measured on 66 painted pictures: the two without
# colour had 0.8 and 1.2 between their strongest and weakest colour channel (of 255), the greyest coloured one 4.8.
COLOUR_FLOOR = 2.5
# Dark all over with nothing lit in it: men in a boat at night were a black screen on a phone (mean 26, brightest twentieth
# from 41). A lit lens or a lamp in the dark is as dark on the whole (31) but has something to look at (56 and more).
MURKY_MEAN, MURKY_LIGHTS = 32.0, 48
SOFT_FAULTS = ('no colour', 'too dark to see')  # Painted again once; one that still has it, and shows its sentence, is kept.
FACE_WIDE = 26  # Of a picture 640 wide, as youtuber/editcheck.py measures it (X10): smaller is a figure, not a face.
_FACES: list = []


def clear_face(picture) -> bool:
    """A face a viewer can look at, by the face finder the thumbnails use. A painted face beside a real person's name reads as
    that person, so a told story shows its people from behind. False where the finder is not installed."""
    import cv2
    import numpy as np
    if not _FACES:
        path = Path(__file__).resolve().parent / 'models' / 'yunet' / 'face_detection_yunet_2023mar.onnx'
        _FACES.append(cv2.FaceDetectorYN.create(str(path), '', (640, 360), 0.8)
                      if path.is_file() and hasattr(cv2, 'FaceDetectorYN') else None)
    if _FACES[0] is None or not hasattr(picture, 'convert'):
        return False
    small = cv2.cvtColor(np.asarray(picture.convert('RGB').resize((640, 360))), cv2.COLOR_RGB2BGR)
    found = _FACES[0].detect(small)[1]
    return found is not None and any(row[2] >= FACE_WIDE for row in found)


# A thing of a room whose description names no place was painted out of doors: "an old waterproof coat on a hook" hung in the night
# sky beside the moon, "a coat over the back of a chair" stood on a cliff with a man in it; "a coat on a peg in a dim hallway"
# was right every time (26 December 2026).
ROOM_THING = re.compile(r"\b(?:coats?|jackets?|oilskins?|uniforms?|hooks?|pegs?|chairs?|armchairs?|tables?|desks?|beds?|bunks?|mattress(?:es)?|cupboards?|"
                        r"wardrobes?|shel(?:f|ves)|drawers?|(?:wall |mantel |grandfather )?clocks?|calendars?|mirrors?|curtains?|carpets?|rugs?|sofas?|cradles?|stoves?|pots and pans|"
                        r"telephones?|typewriters?|pianos?|bookcases?|floor(?:s|boards)?)\b", re.I)
OUT_OF_DOORS = re.compile(r"\b(?:outside|outdoors?|sea(?! (?:boots?|chests?|jackets?))|seaside|ocean|shores?|beach(?:es)?|cliffs?|rocks?|grass|garden|yard|courtyard|streets?|roads?|paths?|fields?|"
                          r"woods?|forest|trees?|snow|sand|mud|river|lake|boats?|decks?|ships?|quay|pier|harbou?r|dock|tower|church|train|car|carriage|wreck\w*|"
                          r"ruins?|sky|porch|roof|graves?|market|square|station|platform|landing|island|hills?|moor|desert|water|underwater)\b", re.I)
A_ROOM = 'inside a dim old room'


def period_dress(text: str, era: str = '') -> str:
    """A description whose people wear what was worn then: airmen of both wars their leather jackets, people before OLD_CLOTHES wool. Used for
    the pictures of a video (fear_scene) and for its thumbnails (thumbs.paint_sources), which are worded elsewhere."""
    text = str(text or '')
    when = period_of(text) or era
    if is_past(when, FLYING_CLOTHES[1]) and not is_past(when, FLYING_CLOTHES[0]):
        text, dressed = FLIGHT_SUIT.subn(FLYING_JACKET, text)
        if not dressed and AIRMAN.search(text) and not DRESSED.search(text) and not NOBODY_THERE.search(text):
            text = AIRMAN.sub(lambda found: f'{found[0]} in {FLYING_JACKET}', text, count=1)
    if is_past(when, OLD_CLOTHES) and SOMEBODY.search(text) and not DRESSED.search(text) and not NOBODY_THERE.search(text):
        clauses = _clauses(text)
        who = next((number for number, clause in enumerate(clauses) if SOMEBODY.search(clause)), 0)
        wool = 'in long dark wool coats and shawls' if re.search(r'\b(?:wom[ae]n|villagers|people|islanders)\b', clauses[who], re.I) else 'in heavy old wool coats and flat caps'
        clauses[who] = SOMEBODY.sub(lambda found: f'{found[0]} {wool}', clauses[who], count=1)
        text = ', '.join(clauses)
    return text


def fear_scene(text: str, era: str = '', region: str = '') -> str:
    """A fear description in nouns that paint right: a tent said to have collapsed is canvas lying flat, and high ground in a
    range of worn-down hills (mixer.ROUNDED) is a treeless hill; a newspaper nobody holds is a tied bundle seen from its
    side. Anything else is unchanged."""
    from mixer import ROUNDED
    text = str(text or '')
    if TENT.search(text) and FALLEN.search(text):
        return FLAT_TENT.format('under drifted snow' if SNOWY.search(f'{text} {era}') else 'on the ground')

    if HEARTH.search(text) and FIRE_OUT.search(text):
        light = next((clause for clause in _clauses(text) if DAY_LIT.search(clause)), '')
        return f'{COLD_HEARTH}, {light}' if light else COLD_HEARTH
    text = NO_FLAG.sub(BARE_POLE, text)
    if CHALKED.search(text) and SLATE.search(text):
        text = SLATE.sub(FRAMED_SLATE, text)
        if not re.search(r'\brooms?\b', text, re.I) and not OUT_OF_DOORS.search(text):
            text = f'{text.rstrip(" .,")} {A_ROOM}'
    if is_past(period_of(text) or era, NO_SWITCHES) and not GREAT_HOUSE.search(text) and not ANYONE.search(text):
        text = SHUT_DOOR.sub(OLD_DOOR, text, count=1)
    text = SEA_BOOTS.sub(lambda found: f'a pair of tall {(found[1] or "old").lower()} leather boots', text)
    if not BIG_SHIP.search(text):
        text = STEAMER.sub(SMALL_STEAMER, text)
    if ROOM_THING.search(text) and not INSIDE.search(text) and not OUT_OF_DOORS.search(text) and not ANYONE.search(text):
        text = f'{text.rstrip(" .,")} {A_ROOM}'
    if WRITES.search(text) and is_past(period_of(text) or era, PEN_AGE):
        text = PEN.sub(DIP_PEN, text)
    if is_past(period_of(text) or era, OLD_CLOTHES) and not lit_by_lamp(text) and not re.search(r'\b(?:lighthouse|gas|signal|street|railway)\b', text, re.I):
        text = OLD_LAMP.sub(OIL_LAMP, text)
    text = period_dress(text, era)

    if NEWSPAPER.search(text) and not ANYONE.search(text):
        text = f"{NEWSPAPER.sub(PAPERS, NO_WRITING_ASKED.sub('', text), count=1)}, seen edge-on"

    def lower(found: re.Match) -> str:
        after, snow = (found[2] or '').strip().lower(), 'snowy ' if 'snow' in found[0].lower() else ''
        if after.startswith('pass'):
            return f'low {snow}saddle between rounded treeless hills'
        return f'smooth {snow}treeless hill{after}' if after.startswith(('slope', 'side')) else f'long smooth {snow}treeless hill{found[1]}'
    return re.sub(r'\ban (?=long|smooth|low)', 'a ', HIGH_GROUND.sub(lower, text)) if ROUNDED.search(f'{region} {text}') else text


def colourless(picture) -> bool:
    """A picture that came out black-and-white. A flat plate (nothing in it) is not judged: that is another fault."""
    try:
        import numpy as np
        small = np.asarray(picture.convert('RGB').resize((96, 54)), np.float32)
        return bool(small.mean(axis=2).std() > 6.0 and (small.max(axis=2) - small.min(axis=2)).mean() < COLOUR_FLOOR)
    except Exception:  # noqa: BLE001 - the other checks still stand
        return False


def murky(picture) -> bool:
    """A picture that is dark all over, with no lit part to look at."""
    try:
        counts = picture.convert('L').histogram()
        total, seen = sum(counts), 0
        for level in range(255, -1, -1):  # The level the brightest twentieth of the picture starts at.
            seen += counts[level]
            if seen >= 0.05 * total:
                break
        return _brightness(picture) < MURKY_MEAN and level < MURKY_LIGHTS
    except Exception:  # noqa: BLE001 - the other checks still stand
        return False


def _brightness(picture) -> float:
    """Mean brightness (0-255), or 255 when it cannot be read: then darkness is not what is wrong with it."""
    try:
        return sum(level * count for level, count in enumerate(picture.convert('L').histogram())) / (picture.width * picture.height)
    except Exception:  # noqa: BLE001 - the other checks still stand
        return 255.0


def picture_faults(matcher, pictures: list, texts: list[str], *, era: str = '', region: str = '') -> list[str]:
    """For each painted fear picture what it may not show although its description never asked for it (a key of FAULT_CURES),
    or ''. One checker call for the batch. Raises when the checker fails."""
    import numpy as np
    from mixer import NATURE, ROUNDED
    from youtuber.pictures import HISTORIC_BEFORE, MODERN_LOOKS
    if not pictures:
        return []
    coats, coats_floor = MODERN_LOOKS[0][1:3]
    asked = [WHOLE_TENT, *(name for name, _ in PEAKS), *(name for name, _ in LETTERS), coats, BURNING, FLAG, BLANK]
    table = np.asarray(matcher.logits(list(pictures), asked), np.float64).reshape(len(pictures), len(asked))
    out = []
    for picture, text, row in zip(pictures, texts, table):
        def seen(name: str, floor: float) -> bool:
            return bool(row[asked.index(name)] >= floor and row[asked.index(name)] > row[-1])  # noqa: B023 - called in this turn
        old = is_past(period_of(text) or era, HISTORIC_BEFORE)
        if _brightness(picture) < BLACK_FLOOR:
            out.append('nearly black')
        elif text.startswith(COLD_HEARTH) and row[asked.index(BURNING)] >= BURNING_FLOOR:
            out.append('a fire burning')
        elif BARE_POLE in text and row[asked.index(FLAG)] >= FLAG_FLOOR:
            out.append('a flag flying')
        elif text.startswith(FLAT_TENT.split('{')[0]) and seen(WHOLE_TENT, WHOLE_TENT_FLOOR):
            out.append('a tent standing whole')
        elif ROUNDED.search(f'{region} {text}') and (NATURE.search(text) or 'hill' in text) and any(seen(*peak) for peak in PEAKS):
            out.append('alpine peaks')
        elif old and ANYONE.search(text) and seen(coats, coats_floor):
            out.append('modern puffer jackets')
        elif clear_face(picture):
            out.append('a clear face')
        elif not WRITTEN.search(NO_WRITING_ASKED.sub('', text)) and any(seen(*thing) for thing in LETTERS):
            out.append('writing')
        elif colourless(picture) and not MONO_ASKED.search(text):
            out.append('no colour')
        elif murky(picture):
            out.append('too dark to see')
        else:
            out.append('')
    return out


# fearcheck.scene_safe's own words, which ask for no writing: they do not make a picture one of a written thing.
NO_WRITING_ASKED = re.compile(r',?\s*with no readable writing', re.I)


# ----- No picture twice in one video -----
# One forest was on screen five times in a chapter of the first real video. Two paintings are twins when their
# difference hashes nearly agree and so do their small grey versions (the hash alone is noise on an empty sky: a
# tent and a mountain under a flat sky were 6 bits apart, their grey versions 0.7 alike).
TWIN_BITS, TWIN_ALIKE = 10, 0.97
TWIN_SEED = 70000


def picture_print(picture):
    """(a 64-bit difference hash, a 32 x 32 grey version): what twin_of compares."""
    import numpy as np
    from archive import dhash
    small = np.asarray(picture.convert('L').resize((32, 32)), np.float64).ravel()
    small = small - small.mean()
    length = float(np.linalg.norm(small))
    return dhash(picture), small / length if length > 1e-6 else small * 0


def twin_of(first, second) -> bool:
    return bin(first[0] ^ second[0]).count('1') <= TWIN_BITS and float(first[1] @ second[1]) >= TWIN_ALIKE


def paint_sentences(painter, descriptions: list[str], *, seeds: list[int] | None = None, style: str = '',
                    genre: str = 'explainer', era: str = '', region: str = '', matcher=None, keep=None,
                    stop=None, lamp_lit: list | None = None, motifs: dict | None = None, safety=None,
                    seen: list | None = None) -> list[dict]:
    """Paint one picture per description, check each against its description and repaint the misses once
    (Napoleon fixes 1-3). For autopilot's _paint_chapter: it replaces painter.paint([f'{text}, {style}' ...]).

    keep(index, picture) is called once for every description that gets a picture: as soon as it is painted when
    there is no matcher and no safety check (as before), else once it passed them. A description whose two pictures
    both fail takes another picture of this batch that shows its thing (the chapter's other pictures), or gets none:
    the caller then shows the host. Returns one report per description: {'prompt', 'thing', 'kind', 'score',
    'fits', 'repainted', 'reused' (index of the picture it took, or None), 'kept', 'checked', 'unsafe' (times it was
    flagged), 'dropped' (flagged twice: no picture)}. A painter failure is raised after the pictures made so far
    were kept (checked first when a matcher or a safety check is given).

    A fear batch turns its light per picture (fear_prompt's shot) and lets FEAR_LAMPS of its descriptions at most
    light their scene with a lamp (lit_by_lamp): lamp_lit is that list, shared by all the chapters of one video when
    the caller passes the same list to each (else the limit is per call). motifs ({motif: pictures}) is shared the
    same way: a striking motif (MOTIFS) is shown MOTIF_LIMIT times at most, then avoided (fear_prompt's avoid). A
    fear batch set in the past also gets period_negative in its negative prompt.

    safety(pictures) -> [True for a picture that may read as a body] (body_flags with the checker): a flagged
    picture is painted once more as its concrete things (concrete_text, SAFE_NEGATIVE) and, flagged again, gets no
    picture at all (report 'dropped'): the caller shows stock video or the host instead. A safety check that fails
    keeps the pictures, as the sentence check does.

    seen (picture_print of every painting kept so far, shared by a video's chapters) finds near-duplicates: a picture
    that looks like an earlier one is painted once more with another seed and shot (report 'twin'). A picture stands
    in for another sentence once at most. A fear description that says nobody is there and shows people is a miss, and so
    is a fear painting with something in it that its story rules out (picture_faults; report 'fault')."""
    descriptions = [str(text or '') for text in descriptions]
    era = era_stamp(era)  # Only what says when: a fact sheet's prose is no period (era_stamp).
    if genre == 'fear':  # Nouns that paint right (fear_scene); an artwork keeps its own words.
        descriptions = [text if art_kind(text, era, region) else fear_scene(text, era, region) for text in descriptions]
    texts = list(descriptions)  # What each picture is painted from: a flagged one's concrete things later.
    seeds = list(seeds) if seeds else [1000 + index for index in range(len(descriptions))]
    kinds = [art_kind(text, era, region) for text in descriptions]
    lamps = lamp_lit if lamp_lit is not None else []
    counts = motifs if motifs is not None else {}
    allowed = []
    for text, kind in zip(descriptions, kinds):
        lit = genre == 'fear' and not kind and lit_by_lamp(text)
        allowed.append(not lit or len(lamps) < FEAR_LAMPS)
        if lit and allowed[-1]:
            lamps.append(text)
    prompts, avoids = [], []
    for index, (text, kind) in enumerate(zip(descriptions, kinds)):
        options = dict(style=style, genre=genre, era=era, region=region, kind=kind, shot=index, lamp=allowed[index])
        prompt, avoid = sentence_prompt(text, **options), frozenset()
        if genre == 'fear' and not kind:
            inside = bool(INSIDE.search(text))
            found = motifs_in(prompt, inside)
            avoid = frozenset(name for name in found if counts.get(name, 0) >= MOTIF_LIMIT)
            if avoid:
                prompt = sentence_prompt(text, **options, avoid=avoid)
                found = motifs_in(prompt, inside)
            for name in found:
                counts[name] = counts.get(name, 0) + 1
        prompts.append(prompt)
        avoids.append(avoid)
    reports = [{'prompt': prompt, 'thing': '', 'kind': kind, 'score': None, 'fits': None, 'repainted': False,
                'reused': None, 'kept': False, 'checked': False, 'unsafe': 0, 'dropped': False, 'twin': False, 'fault': ''}
               for prompt, kind in zip(prompts, kinds)]
    if not descriptions:
        return reports
    plain = ART_NEGATIVE if any(kinds) else NEGATIVE
    dated = period_negative(descriptions, era, genre)
    colour = MONO_NEGATIVE if genre == 'fear' and not any(MONO_ASKED.search(str(text or '')) for text in descriptions) else ''
    negative = negative_for(plain, colour, dated) if dated or colour else plain
    # A picture painted again because it read as a body: the lying figures ruled out first, then the period.
    safe_negative = negative_for(plain, SAFE_NEGATIVE, dated)
    things: list[str] = []
    if matcher is not None:
        try:
            things = [picture_thing(text, genre=genre, era=era, region=region, kind=kind)
                      for text, kind in zip(descriptions, kinds)]
            # The checker knows no word for canvas lying flat: that picture is judged by what it may not show.
            things = ['' if text.startswith(FLAT_TENT.split('{')[0]) else thing for text, thing in zip(descriptions, things)]
        except Exception:  # noqa: BLE001 - without things the pictures go unchecked, as before
            log.warning('The sentence pictures cannot be checked', exc_info=True)
            matcher = None
    for report, thing in zip(reports, things):
        report['thing'] = thing
    twins: dict[int, object] = {}  # Near-duplicates being painted again: kept after all when that fails.
    passed: dict[int, object] = {}  # The checked pictures that show their own thing, for the fallback.

    def give(index: int, picture) -> None:
        if keep is not None:
            keep(index, picture)
        reports[index]['kept'] = True
        if seen is not None:
            mark = mark_of(picture)
            if mark is not None:
                seen.append(mark)

    def mark_of(picture):
        try:
            return picture_print(picture)
        except Exception:  # noqa: BLE001 - a picture that cannot be compared is simply used
            return None

    def twin(picture) -> bool:
        mark = mark_of(picture) if seen else None
        return mark is not None and any(twin_of(mark, other) for other in seen)

    def peopled(pictures: dict) -> set[int]:
        """The pictures of fear descriptions that say nobody is there, or name a tent and nobody, and yet show people
        (thumbs.EMPTY_MARGIN; the first video's tent with two men in it 1.0 to 2.2, empty tents 0.0 and less)."""
        rows = [index for index in sorted(pictures) if genre == 'fear'
                and (SAID_EMPTY.search(texts[index]) or TENT.search(texts[index])) and not ANYONE.search(texts[index]) and things[index]]
        found = set()
        for index in rows:
            thing = re.sub(r'^(?:empty|abandoned|deserted)\s+', '', things[index].removeprefix(FEAR_ASK).removeprefix(PHOTO_ASK))
            thing = 'tent' if TENT.search(thing) else thing
            people, empty = matcher.logits([pictures[index]], [f'{FEAR_ASK}{thing} with people in it',
                                                               f'a dark photo of an empty {thing}'])[0]
            if float(people) - float(empty) > EMPTY_MARGIN:
                found.add(index)
        return found

    def screen(pictures: dict, again: bool) -> dict:
        """The pictures ({index: picture}) that do not read as a body. A flagged one is painted once more as its
        concrete things when again is True (then screened once more); flagged twice, it is dropped."""
        if safety is None or not pictures:
            return pictures
        indices = sorted(pictures)
        try:
            flags = list(safety([pictures[index] for index in indices]))
        except Exception:  # noqa: BLE001 - the safety check failed: the pictures are used unchecked
            log.warning('The painted pictures could not be checked for bodies; they are used unchecked', exc_info=True)
            return pictures
        kept = {index: pictures[index] for index, flag in zip(indices, flags) if not flag}
        flagged = [index for index, flag in zip(indices, flags) if flag]
        for index in flagged:
            reports[index]['unsafe'] += 1
            log.info('Sentence picture %s may read as a body: %s', index + 1, 'painted again' if again else 'dropped')
        if not flagged or not again or (stop is not None and stop.is_set()):
            for index in flagged:
                reports[index]['dropped'] = True
            return kept
        for index in flagged:
            texts[index] = concrete_text(descriptions[index], region)
            if matcher is not None and things:
                things[index] = reports[index]['thing'] = picture_thing(texts[index], genre=genre, era=era,
                                                                        region=region, kind=kinds[index])
        redo = [sentence_prompt(texts[index], style=style, genre=genre, era=era, region=region, kind=kinds[index],
                                shot=index, lamp=False, avoid=avoids[index]) for index in flagged]
        fresh: dict[int, object] = {}
        try:
            painter.paint(redo, seeds=[seeds[index] + SAFE_SEED for index in flagged], look='', negative=safe_negative,
                          on_picture=lambda position, picture: fresh.__setitem__(flagged[position], picture), stop=stop)
        except Exception:  # noqa: BLE001 - those sentences get no painting
            log.warning('The flagged pictures could not be painted again', exc_info=True)
        for index, prompt in zip(flagged, redo):
            reports[index]['safe_prompt'] = prompt
        kept.update(screen(fresh, False))
        for index in flagged:
            reports[index]['dropped'] = index not in kept
        return kept

    def settle(pictures: dict) -> list[int]:
        """Check pictures ({index: picture}) and keep those that pass; returns the indices that failed. When the
        checker fails, every picture is kept unchecked and none failed."""
        import numpy as np
        indices = sorted(pictures)
        try:
            verdicts = check_pictures(matcher, [pictures[index] for index in indices], [things[index] for index in indices])
            crowded = peopled(pictures)
            faults = [''] * len(indices)
            if genre == 'fear':
                plainly = [place for place, index in enumerate(indices) if not kinds[index]]
                for place, fault in zip(plainly, picture_faults(matcher, [pictures[indices[place]] for place in plainly],
                                                                [texts[indices[place]] for place in plainly], era=era, region=region)):
                    faults[place] = fault
        except Exception:  # noqa: BLE001 - the checker failed: the pictures are used unchecked
            log.warning('The sentence picture check failed; the pictures are used unchecked', exc_info=True)
            for index in indices:
                give(index, pictures[index])
            return []
        whole = {}
        if genre == 'fear':  # A plain object says too little by its name alone: its whole description is asked too.
            asks = {index: whole_ask(texts[index], era, region) for index, verdict in zip(indices, verdicts)
                    if not verdict['fits'] and not kinds[index]}
            asks = {index: ask for index, ask in asks.items() if ask}
            try:
                for index, ask in asks.items():
                    whole[index] = float(np.asarray(matcher.logits([pictures[index]], [ask]), np.float64)[0][0])
            except Exception:  # noqa: BLE001 - the first verdict stands
                log.info('The whole descriptions could not be asked', exc_info=True)
        failed = []
        for index, verdict, fault in zip(indices, verdicts, faults):
            if whole.get(index, -99.0) >= SENTENCE_FIT:
                verdict = {**verdict, 'fits': True, 'score': round(whole[index], 3)}
            reports[index].pop('soft', None)
            if fault in SOFT_FAULTS and reports[index]['repainted']:
                reports[index]['soft'] = fault
                fault = ''  # It was painted again for it once: what shows its sentence is better than the picture before, held.
            fits = verdict['fits'] and index not in crowded and not fault
            reports[index]['fault'] = fault
            reports[index].update(score=verdict['score'], fits=fits, checked=True)
            if fits and not reports[index]['twin'] and not reports[index]['repainted'] and twin(pictures[index]):
                log.info('Sentence picture %s looks like an earlier one: painted again', index + 1)
                reports[index]['twin'] = True
                twins[index] = pictures[index]
                failed.append(index)
            elif fits:
                passed[index] = pictures[index]
                give(index, pictures[index])
            else:
                log.info('Sentence picture %s %s', index + 1, f'shows {fault}' if fault else
                         f'does not show "{things[index]}" ({verdict["score"]})')
                failed.append(index)
        return failed

    first: dict[int, object] = {}

    def painted(index: int, picture) -> None:
        first[index] = picture
        if matcher is None and safety is None:
            give(index, picture)

    try:
        painter.paint(prompts, seeds=seeds, look='', negative=negative, on_picture=painted, stop=stop)
    except Exception:
        if first and (matcher is not None or safety is not None):
            safe = screen(first, False)
            if matcher is not None and safe:
                settle(safe)
            else:
                for index in sorted(safe):
                    give(index, safe[index])
        raise
    if matcher is None and safety is None:
        return reports
    first = screen(first, True)
    if matcher is None:
        for index in sorted(first):
            give(index, first[index])
        return reports
    failed = settle(first)
    if not failed or (stop is not None and stop.is_set()):
        return reports
    for index in failed:
        reports[index]['repainted'] = True
    second: dict[int, object] = {}
    cured = {index: ', '.join(part for part in (repaint_text(texts[index], things[index]), FAULT_CURES.get(reports[index]['fault'], ''))
                              if part) for index in failed}
    again = [sentence_prompt(cured[index], style=style, genre=genre, era=era,
                             region=region, kind=kinds[index], shot=index + reports[index]['twin'], lamp=allowed[index], avoid=avoids[index])
             for index in failed]
    unsafe_before = any(reports[index]['unsafe'] for index in failed)
    try:
        painter.paint(again, seeds=[seeds[index] + (TWIN_SEED if reports[index]['twin'] else REPAINT_SEED) for index in failed], look='',
                      negative=safe_negative if unsafe_before else negative,
                      on_picture=lambda position, picture: second.__setitem__(failed[position], picture), stop=stop)
    except Exception:  # noqa: BLE001 - the first round stands; the misses fall back below
        log.warning('The sentence pictures could not be repainted', exc_info=True)
    second = screen(second, False)
    still = (settle(second) if second else []) + [index for index in failed if index not in second]
    grey = [index for index in second if reports[index].get('soft') and index not in still]
    if grey and not (stop is not None and stop.is_set()):
        # Shown, but still black-and-white or too dark (men in a boat came out black, then grey like a real old photo): one more try,
        # asked for both cures. It takes the place of the second only when it shows its sentence.
        third, cure = {}, ', '.join(FAULT_CURES[name] for name in SOFT_FAULTS)
        try:
            painter.paint([sentence_prompt(f'{texts[index]}, {cure}', style=style, genre=genre, era=era, region=region, kind=kinds[index],
                                           shot=index + reports[index]['twin'], lamp=allowed[index], avoid=avoids[index]) for index in grey],
                          seeds=[seeds[index] + 2 * REPAINT_SEED for index in grey], look='', negative=safe_negative if unsafe_before else negative,
                          on_picture=lambda position, picture: third.__setitem__(grey[position], picture), stop=stop)
        except Exception:  # noqa: BLE001 - the second stays
            log.warning('The colourless pictures could not be painted again', exc_info=True)
        before = {index: dict(reports[index]) for index in third}
        third = screen(third, False)
        missed = set(settle(third)) if third else set()
        for index, report in before.items():
            if index not in third or index in missed:
                reports[index].clear()
                reports[index].update(report)
    still = [index for index in still if not reports[index]['dropped']]  # A flagged one is never stood in for.
    for index in [index for index in still if index in twins]:  # Its first picture did show its sentence.
        reports[index]['fits'] = True
        give(index, twins[index])
        still.remove(index)
    still = [index for index in still if things[index]]  # What cannot be checked cannot be stood in for.
    if not still or not passed:
        return reports
    # The fallback: another picture of this batch that passed its own check and shows the missed thing too.
    pool = sorted(passed)
    try:
        import numpy as np
        table = np.asarray(matcher.logits([passed[index] for index in pool], [things[index] for index in still]), np.float64)
    except Exception:  # noqa: BLE001 - no fallback: the host shows those sentences
        log.warning('The fallback pictures could not be checked', exc_info=True)
        return reports
    lent = set()  # Each picture stands in once: one forest stood in for four sentences of a chapter.
    for column, index in enumerate(still):
        rows = [row for row in range(len(pool)) if pool[row] not in lent and table[row, column] >= SENTENCE_FIT]
        # Not the picture right before or after it when another one fits: one cockpit then stood for 29 seconds under two long sentences.
        rows = [row for row in rows if abs(pool[row] - index) > 1] or rows
        if rows:
            row = max(rows, key=lambda row: table[row, column])
            lent.add(pool[row])
            give(index, passed[pool[row]])
            reports[index]['reused'] = pool[row]
    return reports


def sentence_note(reports: list[dict], number: int) -> str:
    """One line for the run's notes about chapter number's checked pictures (paint_sentences' reports), or '' when
    every picture showed its sentence the first time or nothing was checked."""
    twins = sum(1 for report in reports if report.get('twin'))
    repainted = sum(1 for report in reports if report['repainted'] and not report.get('twin'))
    reused = sum(1 for report in reports if report['reused'] is not None)
    missing = sum(1 for report in reports if report['checked'] and not report['kept'])
    alike = (f'{twins} picture{"s" if twins > 1 else ""} looked like an earlier one and '
             f'{"were" if twins > 1 else "was"} painted again') if twins else ''
    if not repainted:
        return f'Chapter {number}: {alike}.' if alike else ''
    parts = [f'{repainted} picture{"s" if repainted > 1 else ""} did not show {"their" if repainted > 1 else "its"} '
             'sentence and {} painted again'.format('were' if repainted > 1 else 'was')]
    if alike:
        parts.append(alike)
    if reused:
        parts.append(f'{reused} then used another picture of the chapter')
    if missing:
        parts.append(f'the host is shown for {missing} that still did not')
    return f'Chapter {number}: ' + '; '.join(parts) + '.'


# ----- Stock clips in the right period (Napoleon fix 4, used by mixer.pick_stock) -----
# The checker is asked the description twice: said in its period, and with what gives today away (MODERN_TELLS).
# Measured on 67 stock previews and Napoleon review frames judged by eye (the integration job's scratchpad,
# pictures/period_final.py): the timeless and period-looking ones (candles, the sea, forests, castles, a quill)
# all scored the period version at least 1.8 higher; "present day <description>" separated them far worse (it
# caught 24 of 38 modern clips where this catches 34; see mixer.PERIOD_GAP).
MODERN_TELLS = 'with modern people, modern clothes, phones, cars, plastic and printed text'
PERIOD_GLUE = re.compile(r"(?:,\s*)?\b(?:in|during|from|of|around|circa|at)?\s*(?:the\s+)?$", re.I)
# The check is for periods before cars and telephones were common: a 1920s street has cars, and a sentence about
# the 2020s is about today. Periods from PAST_BEFORE on (and the named eras after it) are not checked.
PAST_BEFORE = 1910
LATE_ERAS = re.compile(r'edwardian|prohibition|great depression|cold war|world war|ww|first world|second world|'
                       r'belle', re.I)
ORDINALS = {'first': 1, 'second': 2, 'third': 3, 'fourth': 4, 'fifth': 5, 'sixth': 6, 'seventh': 7, 'eighth': 8,
            'ninth': 9, 'tenth': 10, 'eleventh': 11, 'twelfth': 12, 'thirteenth': 13, 'fourteenth': 14,
            'fifteenth': 15, 'sixteenth': 16, 'seventeenth': 17, 'eighteenth': 18, 'nineteenth': 19, 'twentieth': 20}


def is_past(period: str, before: int = PAST_BEFORE) -> bool:
    """True when a period (period_of, or a fear plan's era) is before PAST_BEFORE: "1810s", "December 1900",
    "18th-century", "Victorian"; False for "1920s", "2023", "20th century", "World War II" or ''.
    before moves the line (RECENT_BEFORE for a fact-based story, whose stock clips must not show today: then
    "1959", "the 1970s" and "World War II" are past too)."""
    period = str(period or '')
    year = re.search(r'(?<!\d)(\d{4})(?!\d)', period)
    if year:
        return int(year.group(1)) < before
    century = re.search(r'(\d{1,2})(?:st|nd|rd|th)[- ]century|(\w+)[- ]century', period, re.I)
    if century:
        number = int(century.group(1)) if century.group(1) else ORDINALS.get(century.group(2).lower(), 99)
        return (number - 1) * 100 < before - 10  # The 19th century, not the 20th.
    # A named era: "Victorian", "medieval"; the later ones ("Cold War") only when the line was moved.
    return bool(PERIOD.search(period)) and (before > PAST_BEFORE or not LATE_ERAS.search(period))


# A fact-based story set before RECENT_BEFORE (Dyatlov Pass, 1959) is checked too (owner rule 11: real stock video
# carries the scenery lines, and it must not show today): cars and telephones existed, so the tells are today's.
RECENT_BEFORE = 2000
RECENT_TELLS = 'with modern cars, smartphones, bright modern sportswear, plastic, road signs and printed text'


def period_twins(description: str, era: str = '', before: int = PAST_BEFORE) -> tuple[str, str] | None:
    """(the description said in its period, the same with what gives today away), or None when it names no
    period from before PAST_BEFORE (nor does era). "a busy street market in the 1790s" -> ("1790s a busy street
    market", "a busy street market with modern people, modern clothes, phones, cars, plastic and printed text").
    before (RECENT_BEFORE) also checks the periods from PAST_BEFORE up to it, against RECENT_TELLS."""
    description = ' '.join(str(description or '').split())
    period = period_of(description) or str(era or '').strip()
    if not period or not is_past(period, before):
        return None
    tells = MODERN_TELLS if is_past(period) else RECENT_TELLS
    found = PERIOD.search(description)
    base = description
    if found:
        before = re.sub(r'(?:^|\s)(?:an?|the)\s*$', '', PERIOD_GLUE.sub('', description[:found.start()]), flags=re.I)
        base = f'{before} {description[found.end():]}'
    base = ' '.join(re.sub(r'^[\s,;:-]+|[\s,;:-]+$', '', base).split())
    base = re.sub(r'\s+,', ',', re.sub(r',\s*,', ',', base))
    if not base:
        return None
    return f'{period} {base}', f'{base} {tells}'
