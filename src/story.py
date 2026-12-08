import os, json, re
from collections import Counter

OUT_DIR = "outputs"
PEOPLE = ["man", "woman", "boy", "girl", "child", "baby", "person", "people", "dog", "cat"]

def words(s):
    return set(re.findall(r"[a-z]+", s.lower()))

def plan(captions):
    # drop near-duplicate captions (high word overlap with a kept one)
    events = []
    for c in captions:
        if all(len(words(c) & words(e)) / max(len(words(c) | words(e)), 1) < 0.6 for e in events):
            events.append(c)
    # main characters = most common subjects across all captions
    counts = Counter(w for c in captions for w in re.findall(r"[a-z]+", c.lower()) if w in PEOPLE)
    return {"events": events, "characters": [w for w, _ in counts.most_common(2)]}

def template_story(events):
    leads = ["The video begins with", "Then", "Next", "After that"]
    parts = []
    for i, e in enumerate(events):
        if i == len(events) - 1 and len(events) > 1:
            lead = "Finally"
        else:
            lead = leads[min(i, len(leads) - 1)]
        sep = " " if lead == "The video begins with" else ", "
        parts.append(f"{lead}{sep}{e}.")
    return " ".join(parts)

def llm_story(events):
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return None
    try:
        import anthropic
        client = anthropic.Anthropic()
        numbered = "\n".join(f"{i+1}. {e}" for i, e in enumerate(events))
        prompt = ("These are descriptions of consecutive moments in one video. Write a short "
                  "story (3-5 sentences) that follows them in order with smooth transitions. "
                  "Use only what the descriptions say; do not invent new events.\n\n" + numbered)
        msg = client.messages.create(model="claude-sonnet-5-5", max_tokens=400,
                                     messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text.strip()
    except Exception as e:
        print("LLM failed, using template:", e)
        return None

for video in sorted(os.listdir(OUT_DIR)):
    cap_file = os.path.join(OUT_DIR, video, "captions.json")
    if not os.path.exists(cap_file):
        continue
    captions = [r["caption"] for r in json.load(open(cap_file))]
    p = plan(captions)
    story = llm_story(p["events"]) or template_story(p["events"])
    json.dump(p, open(os.path.join(OUT_DIR, video, "plan.json"), "w"), indent=2)
    open(os.path.join(OUT_DIR, video, "story.txt"), "w").write(story)
    print(video, "->", story)