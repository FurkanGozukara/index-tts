<!-- SECOURSES:START -->
<div align="center">

# IndexTTS2 Voice Cloning App: The First SECourses Version

**IndexTTS2 text to speech with emotion control and an easier Gradio app, kept from September 2025. Members now use its successor, Ultimate TTS.**

<a href="https://www.patreon.com/posts/139297407"><img src="https://img.shields.io/badge/Patreon-Get%20the%20files-F96854?style=for-the-badge&amp;logo=patreon&amp;logoColor=white" alt="Ultimate TTS: Voice Cloning &amp; Training App With IndexTTS 2.5 &amp; OmniVoice"></a>
<a href="https://furkangozukara.com/apps/ultimate-tts-voice-cloning-training-app-with-indextts-2-5-omnivoice/"><img src="https://img.shields.io/badge/Guide-furkangozukara.com-0EA5E9?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Guide on furkangozukara.com"></a>
<a href="https://www.youtube.com/watch?v=YbgFVKWB7hs"><img src="https://img.shields.io/badge/YouTube-SECourses-C50C0C?style=for-the-badge&amp;logo=youtube&amp;logoColor=white" alt="SECourses video tutorial on YouTube"></a>
<a href="https://discord.com/servers/software-engineering-courses-secourses-772774097734074388"><img src="https://img.shields.io/badge/Discord-Community-5865F2?style=for-the-badge&amp;logo=discord&amp;logoColor=white" alt="SECourses Discord community"></a>

</div>

> [!IMPORTANT]
> **This copy is made for SECourses Patreon members.** Get the 1-click installer, the files and every update from this Patreon post: **[Ultimate TTS: Voice Cloning & Training App With IndexTTS 2.5 & OmniVoice](https://www.patreon.com/posts/139297407)**
>
> Not a member, or have a question about the SECourses files? Ask me through [the About page of furkangozukara.com](https://furkangozukara.com/about/).
>
> Original project: [index-tts/index-tts](https://github.com/index-tts/index-tts)

IndexTTS2 is an open speech model that copies a voice from a short sample, without training, and lets you steer the emotion. The model and its code come from [index-tts/index-tts](https://github.com/index-tts/index-tts).

This fork holds the first app SECourses built on it. The work moved to [Premium_IndexTTS2_SECourses](https://github.com/FurkanGozukara/Premium_IndexTTS2_SECourses), which runs IndexTTS 2.5, OmniVoice and AuK and can also train voices. For a new install, take the current app from Patreon.

## 📺 Video tutorials

<table>
<tr>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=YbgFVKWB7hs"><img src="https://img.youtube.com/vi/YbgFVKWB7hs/maxresdefault.jpg" width="100%" alt="IndexTTS2 Just Got a 1-Click App: Instant Voice Cloning and Long Text to Speech"></a><br><a href="https://www.youtube.com/watch?v=YbgFVKWB7hs"><b>IndexTTS2 Just Got a 1-Click App: Instant Voice Cloning and Long Text to Speech</b></a><br><a href="https://furkangozukara.com/videos/this-video-s-narration-is-a-cloned-voice-indextts2-0-shot-voice/">Chapters, notes and transcript</a></td>
<td width="50%" align="center" valign="top"><a href="https://www.youtube.com/watch?v=jf5IlYaJvdc"><img src="https://img.youtube.com/vi/jf5IlYaJvdc/maxresdefault.jpg" width="100%" alt="Narrate a Whole Story in Your Own Voice: IndexTTS 2.5 Long-Form Text to Speech"></a><br><a href="https://www.youtube.com/watch?v=jf5IlYaJvdc"><b>Narrate a Whole Story in Your Own Voice: IndexTTS 2.5 Long-Form Text to Speech</b></a><br><a href="https://furkangozukara.com/videos/make-your-voice-say-words-you-never-recorded-indextts-2-5-voice/">Chapters, notes and transcript</a></td>
</tr>
</table>

## What the first SECourses version added

- A new layout with the voice sample, the text and the result side by side
- A voice sample from any video or audio file, with time ranges such as `1:3; 7:11` cut out and joined
- Every emotion control visible at once
- Output names, automatic numbering and a button for the outputs folder
- MP3 export with a bitrate choice
- Low Memory Mode, and an option that stops VRAM from filling up over many runs
- Sampling, segment length and silence settings for fine control

## Emotion control in IndexTTS2

| Method | How it works |
|---|---|
| Same as the speaker | Uses the feeling in the voice sample |
| Reference audio | Takes the emotion from a second recording |
| Sliders | Joy, anger, sadness, fear, disgust, depression, surprise and calm |
| Text | You describe the feeling in words |

## Tips for a good voice clone

- Use a clean recording of one speaker, without music or echo. The app accepts 3 to 90 seconds.
- Turn on Low Memory Mode on a small GPU.
- Long text is split into segments by itself, so you can paste a full chapter.

## Files

| Path | Content |
|---|---|
| `webui.py` | The Gradio app of this version |
| `indextts/` | The IndexTTS2 model code |
| `examples/` | Example prompts and voices |
| `docs/` | Documents of the original project |
| `archive/` | Notes about the older IndexTTS versions |

## 📖 Guides on furkangozukara.com

- [Ultimate TTS: Voice Cloning & Training App With IndexTTS 2.5 & OmniVoice](https://furkangozukara.com/apps/ultimate-tts-voice-cloning-training-app-with-indextts-2-5-omnivoice/): Ultimate Text to Speech Generator clones any voice from a short clip and trains your own voice; IndexTTS 2.5 made 31 s of speech in 18 s on an RTX 5090.
- [Best Local TTS Voice Cloning in 2026 With IndexTTS 2.5, OmniVoice and AuK](https://furkangozukara.com/guides/best-local-tts-voice-cloning/): Best local TTS voice cloning 2026 options compared, with IndexTTS 2.5, OmniVoice and AuK for cloning and training, RVC for conversion, and GPUs from 6 GB.
- [AI Text to Speech (TTS), Voice Cloning & Speech to Text Tutorials](https://furkangozukara.com/playlists/tts-tutorials/): Generate natural speech from text and clone a voice from a short sample on your own PC.
- [Voice, Text-to-Speech, Transcription and Music AI](https://furkangozukara.com/topics/voice-tts-music/): Ultimate TTS and voice cloning, IndexTTS, RVC, Whisper-WebUI transcription, ACE-Step and LeVo song generators, MMAudio and other audio apps.

## 🧩 Related SECourses apps and posts

- **[IndexTTS 2.5 Premium Guide: Voice Cloning, Training & Audiobooks](https://www.patreon.com/posts/168604730)**: IndexTTS 2.5 Premium guide to the SECourses voice cloning and generation app: long-form narration, LoRA/DoRA voice training, batches and low-VRAM setup. ([guide](https://furkangozukara.com/apps/indextts-2-5-premium-guide-voice-cloning-training-audiobooks/))
- **[Ultimate TTS Tutorial: Voice Training & Cloning in 600+ Languages](https://www.patreon.com/posts/171602864)**: Ultimate TTS full Windows tutorial covering voice cloning, automatic take selection, multilingual speech and OmniVoice full fine-tuning in 600+ languages. ([guide](https://furkangozukara.com/apps/ultimate-tts-tutorial-voice-training-cloning-in-600-languages/))

## ❓ Questions and answers

**Where is the current IndexTTS installer from SECourses?**

In the [Ultimate TTS post on Patreon](https://www.patreon.com/posts/139297407). It installs IndexTTS 2.5 together with OmniVoice and AuK.

**How long should the reference audio be?**

This app takes 3 to 90 seconds. A clean sample matters more than a long one; the voice in our [first video](https://www.youtube.com/watch?v=YbgFVKWB7hs) came from a 22 second clip.

**Does IndexTTS2 need training to clone a voice?**

No. It copies the voice directly from the sample. Training is an extra step in the newer app, for a closer match.

## 🔗 SECourses links

[Patreon](https://www.patreon.com/c/SECourses) · [furkangozukara.com](https://furkangozukara.com/) · [YouTube](https://www.youtube.com/@SECourses) · [Discord](https://discord.com/servers/software-engineering-courses-secourses-772774097734074388) · [Stable Diffusion and generative AI hub](https://github.com/FurkanGozukara/Stable-Diffusion) · [About Dr. Furkan Gözükara](https://furkangozukara.com/about/)

<!-- SECOURSES:END -->
