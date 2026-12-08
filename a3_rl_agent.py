#!/usr/bin/env python3
"""
DSAI 582 - Assignment 3: Reinforcement Learning for a Tool-Using Agent
Student: Can Deniz Yildiz (2026705036)

One program does everything, in this order:
  1. builds the fictional-university database (seed = student ID) and the
     30 training / 20 test questions with reference answers,
  2. evaluates the base model on the test questions (greedy decoding),
  3. trains LoRA parameters with REINFORCE + moving-average reward baseline
     (100 optimizer updates),
  4. evaluates the trained model on the same test questions with the same
     decoding settings, and writes logs, the adapter and a results summary.

TOOL-REQUEST FORMAT (the whole protocol)
  Each assistant turn is exactly one line. Only the first line is read.
      CALL search("keywords")     -> matching record IDs + short descriptions
      CALL read_record("ID")      -> the complete record
      ANSWER: <short answer>      -> ends the episode
  Quotes around the argument are optional; keywords are case-insensitive.
  A request is INVALID if it (a) does not match one of the three line forms,
  (b) is a search with no usable keyword, or (c) asks for a record ID that
  does not exist. Invalid requests receive an error observation, count toward
  the 4-call limit and cost the same 0.05 as any other tool call.
  After the 4th tool call the model must answer; if its next line is not an
  ANSWER line the episode ends without an answer (counted as incorrect).

REWARD
  +1 if the final answer is correct, 0 otherwise, minus 0.05 per tool call.

PROMPT VARIANTS (same tools, parser, reward and questions in both)
  --prompt v1 : one worked example written inside the system prompt
  --prompt v2 : (default) two worked examples given as real chat turns

Usage
  python a3_rl_agent.py --selftest     # environment tests, no model needed
  python a3_rl_agent.py --smoke        # 2 updates on 3 test questions
  python a3_rl_agent.py                # full run (100 updates), prompt v2
  python a3_rl_agent.py --prompt v1    # full run with prompt v1
"""
import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
import time

STUDENT_ID = 2026705036
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_TOOL_CALLS = 4
TOOL_PENALTY = 0.05
UNIVERSITY = "Karasu Technical University"

# --------------------------------------------------------------------------
# 1. Database
# --------------------------------------------------------------------------
FIRST_NAMES = ["Elif", "Marcus", "Yuki", "Leila", "Tomas", "Ingrid", "Kerem",
               "Amara", "Dmitri", "Sofia", "Arjun", "Helena", "Baran", "Noor",
               "Felix", "Defne"]
LAST_NAMES = ["Aydemir", "Lindqvist", "Okafor", "Tanaka", "Moreau",
              "Castellan", "Yilmazer", "Novak", "Haddad", "Petrakis",
              "Sorensen", "Karaca", "Whitlock", "Banerjee", "Demirtas",
              "Ferreira"]
TITLES = ["Professor", "Associate Professor", "Assistant Professor"]

# department -> (building letter, course-code prefix, research areas)
DEPARTMENTS = {
    "Computer Engineering": ("A", "CMPE", ["reinforcement learning", "computer vision",
                                           "distributed systems", "natural language processing"]),
    "Physics": ("B", "PHYS", ["quantum optics", "condensed matter theory",
                              "astroparticle physics"]),
    "Mathematics": ("C", "MATH", ["algebraic topology", "numerical analysis",
                                  "probability theory"]),
    "Electrical Engineering": ("D", "EE", ["power electronics", "signal processing",
                                           "wireless communication"]),
    "Industrial Engineering": ("E", "IE", ["supply chain optimization", "queueing theory",
                                           "decision analysis"]),
    "Molecular Biology": ("F", "BIO", ["protein folding", "genome editing",
                                       "synthetic biology"]),
}
COURSE_POOL = [
    ("Machine Learning", "Computer Engineering"),
    ("Operating Systems", "Computer Engineering"),
    ("Database Systems", "Computer Engineering"),
    ("Computer Networks", "Computer Engineering"),
    ("Quantum Mechanics", "Physics"),
    ("Statistical Physics", "Physics"),
    ("Electromagnetism", "Physics"),
    ("Linear Algebra", "Mathematics"),
    ("Real Analysis", "Mathematics"),
    ("Differential Equations", "Mathematics"),
    ("Digital Signal Processing", "Electrical Engineering"),
    ("Control Systems", "Electrical Engineering"),
    ("Circuit Theory", "Electrical Engineering"),
    ("Operations Research", "Industrial Engineering"),
    ("Engineering Economics", "Industrial Engineering"),
    ("Molecular Genetics", "Molecular Biology"),
    ("Biochemistry", "Molecular Biology"),
    ("Cell Biology", "Molecular Biology"),
]
PROJECT_POOL = [
    ("Adaptive Robotics for Precision Agriculture", "Computer Engineering"),
    ("Multilingual Speech Models for Rare Languages", "Computer Engineering"),
    ("Quantum Sensors for Earthquake Early Warning", "Physics"),
    ("Topological Methods for Climate Data", "Mathematics"),
    ("Low-Power Chips for Wearable Health Monitors", "Electrical Engineering"),
    ("Smart Scheduling of Urban Bus Fleets", "Industrial Engineering"),
    ("Drought-Resistant Wheat through Gene Screening", "Molecular Biology"),
]
AGENCIES = ["TUBITAK", "European Research Council", "Horizon Europe",
            "National Science Fund", "Ministry of Industry",
            "Marmara Development Agency"]


def build_database(seed=STUDENT_ID):
    """10 faculty members, 10 courses, 5 research projects (deterministic)."""
    rng = random.Random(seed)
    dept_names = list(DEPARTMENTS)

    # Faculty: every department gets one member, 4 extra (max 3 per department)
    depts = dept_names + rng.sample(dept_names * 2, 4)
    rng.shuffle(depts)
    firsts = rng.sample(FIRST_NAMES, 10)
    lasts = rng.sample(LAST_NAMES, 10)
    office_nums = rng.sample(range(101, 499), 10)
    free_areas = {d: list(v[2]) for d, v in DEPARTMENTS.items()}
    for d in free_areas:
        rng.shuffle(free_areas[d])
    faculty = []
    for i in range(10):
        d = depts[i]
        name = firsts[i] + " " + lasts[i]
        faculty.append({
            "id": "F%02d" % (i + 1), "type": "faculty", "name": name,
            "title": rng.choice(TITLES), "department": d,
            "research_area": free_areas[d].pop(),
            "office": "%s-%d" % (DEPARTMENTS[d][0], office_nums[i]),
            "email": "%s.%s@ktu.example" % (firsts[i].lower(), lasts[i].lower()),
            "joined_year": rng.randint(2004, 2023),
        })
    by_dept = {}
    for f in faculty:
        by_dept.setdefault(f["department"], []).append(f)

    # Courses: "Machine Learning" (the assignment's example) is always present
    chosen = [COURSE_POOL[0]] + rng.sample(COURSE_POOL[1:], 9)
    rng.shuffle(chosen)
    code_nums = rng.sample(range(201, 599), 10)
    courses = []
    for i, (title, d) in enumerate(chosen):
        inst = rng.choice(by_dept[d])
        courses.append({
            "id": "C%02d" % (i + 1), "type": "course",
            "code": "%s %d" % (DEPARTMENTS[d][1], code_nums[i]), "title": title,
            "instructor_id": inst["id"], "instructor_name": inst["name"],
            "credits": rng.choice([3, 4]), "semester": rng.choice(["Fall", "Spring"]),
        })

    # Research projects
    chosen_p = rng.sample(PROJECT_POOL, 5)
    agencies = rng.sample(AGENCIES, 5)
    years = rng.sample(range(2019, 2026), 5)
    projects = []
    for i, (title, d) in enumerate(chosen_p):
        pi = rng.choice(by_dept[d])
        projects.append({
            "id": "P%02d" % (i + 1), "type": "project", "title": title,
            "pi_id": pi["id"], "pi_name": pi["name"],
            "funding_agency": agencies[i], "start_year": years[i],
            "duration_years": rng.choice([2, 3, 4]),
            "budget_usd": rng.randrange(15, 95) * 10000,
        })
    return faculty + courses + projects


STOPWORDS = set("""a an the of for in on at to and or is are was does do did who what which
where when how many much by with from that this it its be belong belongs course project
instructor department professor faculty university dr prof please tell me find""".split())


def _tokens(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


class UniversityDB:
    """Local database with the two tools required by the assignment."""

    def __init__(self, records):
        self.records = {r["id"]: r for r in records}
        self._index = []
        for r in records:
            main = r.get("name") or r.get("title")
            main_tok = set(_tokens(main)) | set(_tokens(r.get("code", "")))
            other_tok = {r["id"].lower()}
            for k, v in r.items():
                if k not in ("id", "type", "name", "title", "code") or (k == "title" and r["type"] == "faculty"):
                    other_tok |= set(_tokens(v))
            self._index.append((r["id"], main_tok, other_tok - main_tok))

    def by_type(self, t):
        return [r for r in self.records.values() if r["type"] == t]

    def short(self, r):
        if r["type"] == "faculty":
            return "%s | faculty | %s" % (r["id"], r["name"])
        if r["type"] == "course":
            return "%s | course | %s (%s)" % (r["id"], r["title"], r["code"])
        return "%s | project | %s" % (r["id"], r["title"])

    def search_ids(self, query, k=5):
        q = set(t for t in _tokens(query) if t not in STOPWORDS)
        scored = []
        for rid, main_tok, other_tok in self._index:
            s = 2 * len(q & main_tok) + len(q & other_tok)
            if s > 0:
                scored.append((-s, rid))
        scored.sort()
        return [rid for _, rid in scored[:k]]

    def search(self, query):
        """Tool 1. Returns (ok, text). ok=False means an invalid request."""
        if not [t for t in _tokens(query) if t not in STOPWORDS]:
            return False, "ERROR: search needs at least one keyword."
        ids = self.search_ids(query)
        if not ids:
            return True, "No matching records."
        return True, "\n".join(self.short(self.records[i]) for i in ids)

    def read_record(self, rid):
        """Tool 2. Returns (ok, text). ok=False means an invalid request."""
        rid = str(rid).strip().upper()
        if rid not in self.records:
            return False, ("ERROR: no record with ID '%s'. " % rid) + ID_HINT[PROMPT["style"]]
        return True, json.dumps(self.records[rid])


# --------------------------------------------------------------------------
# 2. Questions with reference answers
# --------------------------------------------------------------------------
def build_questions(db, seed=STUDENT_ID):
    """30 training + 20 test questions. No (template, entity) pair is shared."""
    rng = random.Random(seed + 1)
    F = {r["id"]: r for r in db.by_type("faculty")}
    one, two = [], []

    def add(pool, q, ans, domain, hops, gold):
        pool.append({"question": q, "answer": str(ans), "domain": domain,
                     "hops": hops, "gold": gold + ["ANSWER: %s" % ans]})

    for f in F.values():
        g = ['CALL search("%s")' % f["name"], 'CALL read_record("%s")' % f["id"]]
        add(one, "Which department does %s belong to?" % f["name"], f["department"], "department", 1, g)
        add(one, "What is the research area of %s?" % f["name"], f["research_area"], "research_area", 1, g)
        add(one, "What is the office of %s?" % f["name"], f["office"], "office", 1, g)
    for c in db.by_type("course"):
        f = F[c["instructor_id"]]
        g = ['CALL search("%s")' % c["title"], 'CALL read_record("%s")' % c["id"]]
        g2 = g + ['CALL read_record("%s")' % f["id"]]
        t = c["title"]
        add(one, "Who is the instructor of the course %s?" % t, c["instructor_name"], "person", 1, g)
        add(one, "How many credits is the course %s?" % t, c["credits"], "credits", 1, g)
        add(one, "In which semester is the course %s offered?" % t, c["semester"], "semester", 1, g)
        add(two, "Which department does the instructor of %s belong to?" % t, f["department"], "department", 2, g2)
        add(two, "What is the research area of the instructor of %s?" % t, f["research_area"], "research_area", 2, g2)
        add(two, "What is the office of the instructor of %s?" % t, f["office"], "office", 2, g2)
    for p in db.by_type("project"):
        f = F[p["pi_id"]]
        g = ['CALL search("%s")' % p["title"], 'CALL read_record("%s")' % p["id"]]
        g2 = g + ['CALL read_record("%s")' % f["id"]]
        t = p["title"]
        add(one, "Who is the principal investigator of the project %s?" % t, p["pi_name"], "person", 1, g)
        add(one, "Which agency funds the project %s?" % t, p["funding_agency"], "agency", 1, g)
        add(one, "In which year did the project %s start?" % t, p["start_year"], "year", 1, g)
        add(two, "Which department does the principal investigator of the project %s belong to?" % t,
            f["department"], "department", 2, g2)
        add(two, "What is the research area of the principal investigator of the project %s?" % t,
            f["research_area"], "research_area", 2, g2)

    rng.shuffle(one)
    rng.shuffle(two)
    train = one[:18] + two[:12]
    test = one[18:30] + two[12:20]
    rng.shuffle(train)
    rng.shuffle(test)
    for i, q in enumerate(train):
        q["qid"] = "train-%02d" % (i + 1)
    for i, q in enumerate(test):
        q["qid"] = "test-%02d" % (i + 1)
    return train, test


def answer_domains(db):
    """All possible values per answer type; used to reject 'list everything' answers."""
    fac, crs, prj = db.by_type("faculty"), db.by_type("course"), db.by_type("project")
    return {
        "department": sorted(set(f["department"] for f in fac)),
        "research_area": sorted(set(f["research_area"] for f in fac)),
        "office": sorted(set(f["office"] for f in fac)),
        "person": sorted(set(f["name"] for f in fac)),
        "credits": ["3", "4"],
        "semester": ["Fall", "Spring"],
        "agency": sorted(set(p["funding_agency"] for p in prj)),
        "year": sorted(set(str(p["start_year"]) for p in prj)),
    }


def _norm(s):
    return " ".join(re.findall(r"[a-z0-9]+", str(s).lower()))


def _has(haystack, phrase):
    return (" " + phrase + " ") in (" " + haystack + " ")


def is_correct(pred, ref, distractors):
    """Correct = the reference appears in the answer (case/punctuation-insensitive,
    whole words) and no other value of the same answer type appears."""
    p, r = _norm(pred), _norm(ref)
    if not p or not _has(p, r):
        return False
    for d in distractors:
        nd = _norm(d)
        if nd != r and _has(p, nd):
            return False
    return True


# --------------------------------------------------------------------------
# 3. Agent protocol and environment loop
# --------------------------------------------------------------------------
SYSTEM_PROMPT = """You are the information assistant of %s. Answer the user's question by looking it up in the university database with the tools below.

TOOLS
CALL search("keywords")    -> lists matching records as: ID | type | short description
CALL read_record("ID")     -> returns the complete record (IDs look like F03, C07 or P02)

FORMAT
Every reply must be exactly ONE line and nothing else:
- a tool request:   CALL search("...")   or   CALL read_record("...")
- or the final answer:   ANSWER: <short answer>
You may make at most 4 tool requests, then you must give the final answer.
Do not guess. Use only information returned by the tools.

EXAMPLE
Question: Which department does the instructor of Medieval History belong to?
CALL search("Medieval History")
Observation: C42 | course | Medieval History (HIST 310)
CALL read_record("C42")
Observation: {"id": "C42", "type": "course", "code": "HIST 310", "title": "Medieval History", "instructor_id": "F17", "instructor_name": "Jane Doe", "credits": 3, "semester": "Fall"}
CALL read_record("F17")
Observation: {"id": "F17", "type": "faculty", "name": "Jane Doe", "title": "Professor", "department": "History", "research_area": "Byzantine trade", "office": "H-120", "email": "jane.doe@ktu.example", "joined_year": 2011}
ANSWER: History""" % UNIVERSITY

SYSTEM_PROMPT_V2 = """You are the information assistant of %s. You answer questions by looking them up in the university database.

Reply with exactly ONE line per turn, in one of these three forms:
CALL search("keywords")
CALL read_record("ID")
ANSWER: <short answer>

search lists matching records as: ID | type | name. read_record returns the complete record for an ID that appeared in a search result or inside another record.
Always read the relevant record before answering; never guess. You may make at most 4 CALL requests. The final answer must start with ANSWER: and contain only the answer.""" % UNIVERSITY

_DEMO_FACULTY = ('{"id": "F17", "type": "faculty", "name": "Jane Doe", "title": "Professor", "department": "History", '
                 '"research_area": "Byzantine trade", "office": "H-120", "email": "jane.doe@ktu.example", "joined_year": 2011}')
DEMOS_V2 = [   # fictional records; none of these IDs or names exist in the database
    ("user", "Question: How many credits is the course Medieval History?"),
    ("assistant", 'CALL search("Medieval History")'),
    ("user", "Observation: C42 | course | Medieval History (HIST 310)"),
    ("assistant", 'CALL read_record("C42")'),
    ("user", 'Observation: {"id": "C42", "type": "course", "code": "HIST 310", "title": "Medieval History", '
             '"instructor_id": "F17", "instructor_name": "Jane Doe", "credits": 3, "semester": "Fall"}'),
    ("assistant", "ANSWER: 3"),
    ("user", "Question: Which department does the principal investigator of the project Ancient Trade Routes belong to?"),
    ("assistant", 'CALL search("Ancient Trade Routes")'),
    ("user", "Observation: P31 | project | Ancient Trade Routes"),
    ("assistant", 'CALL read_record("P31")'),
    ("user", 'Observation: {"id": "P31", "type": "project", "title": "Ancient Trade Routes", "pi_id": "F17", '
             '"pi_name": "Jane Doe", "funding_agency": "Heritage Fund", "start_year": 2018, "duration_years": 3, '
             '"budget_usd": 250000}'),
    ("assistant", 'CALL read_record("F17")'),
    ("user", "Observation: " + _DEMO_FACULTY),
    ("assistant", "ANSWER: History"),
]
ID_HINT = {"v1": "IDs look like F03, C07 or P02.",
           "v2": "Use an ID exactly as it appears in a search result or in a record."}
PROMPT = {"style": "v2"}


def set_prompt(style):
    assert style in ("v1", "v2")
    PROMPT["style"] = style


def initial_messages(question):
    """Context given to the model before its first turn."""
    if PROMPT["style"] == "v1":
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    else:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT_V2}]
        msgs += [{"role": r, "content": c} for r, c in DEMOS_V2]
    msgs.append({"role": "user", "content": "Question: " + question})
    return msgs


CALL_RE = re.compile(r"^CALL\s+(search|read_record)\s*\(\s*[\"']?(.*?)[\"']?\s*\)\s*$", re.I)
ANSWER_RE = re.compile(r"^ANSWER\s*:\s*(.*)$", re.I)
FORMAT_ERROR = ('ERROR: invalid request. Reply with one line: CALL search("keywords"), '
                'CALL read_record("ID") or ANSWER: <short answer>.')
LIMIT_NOTE = "\nTool-call limit reached. Reply now with: ANSWER: <short answer>"


def first_line(text):
    for line in str(text).splitlines():
        if line.strip():
            return line.strip()
    return ""


def parse_action(text):
    """Returns (kind, argument); kind is 'answer', 'search', 'read_record' or 'invalid'."""
    line = first_line(text)
    m = ANSWER_RE.match(line)
    if m:
        return "answer", m.group(1).strip()
    m = CALL_RE.match(line)
    if m:
        return m.group(1).lower(), m.group(2).strip()
    return "invalid", line


def run_episode(act, q, db, domains, sample):
    """One interaction. `act(messages, sample)` returns
    (generated_text, prompt_token_ids, generated_token_ids, sampling_logprobs)."""
    messages = initial_messages(q["question"])
    n_context = len(messages) - 1          # system prompt (+ demonstrations)
    turns = []
    tool_calls = invalid = 0
    answer = None
    no_answer = False
    while True:
        text, prompt_ids, gen_ids, logps = act(messages, sample)
        turns.append((prompt_ids, gen_ids, logps))
        line = first_line(text)
        messages.append({"role": "assistant", "content": line})
        kind, arg = parse_action(line)
        if kind == "answer":
            answer = arg
            break
        if tool_calls >= MAX_TOOL_CALLS:      # had to answer, did not
            no_answer = True
            break
        tool_calls += 1
        if kind == "search":
            ok, obs = db.search(arg)
        elif kind == "read_record":
            ok, obs = db.read_record(arg)
        else:
            ok, obs = False, FORMAT_ERROR
        if not ok:
            invalid += 1
        if tool_calls == MAX_TOOL_CALLS:
            obs += LIMIT_NOTE
        messages.append({"role": "user", "content": "Observation: " + obs})
    correct = answer is not None and is_correct(answer, q["answer"], domains[q["domain"]])
    reward = (1.0 if correct else 0.0) - TOOL_PENALTY * tool_calls
    return {"qid": q["qid"], "question": q["question"], "reference": q["answer"],
            "hops": q["hops"], "answer": answer, "correct": bool(correct),
            "tool_calls": tool_calls, "invalid": invalid, "no_answer": no_answer,
            "reward": round(reward, 4), "transcript": messages[n_context:], "turns": turns}


def summarize(episodes):
    n = len(episodes)
    reqs = sum(e["tool_calls"] for e in episodes)
    out = {
        "n": n,
        "accuracy": sum(e["correct"] for e in episodes) / n,
        "avg_tool_calls": reqs / n,
        "invalid_pct": 100.0 * sum(e["invalid"] for e in episodes) / max(reqs, 1),
        "no_answer": sum(e["no_answer"] for e in episodes),
        "avg_reward": sum(e["reward"] for e in episodes) / n,
    }
    for h in (1, 2):
        sub = [e for e in episodes if e["hops"] == h]
        if sub:
            out["accuracy_%dhop" % h] = sum(e["correct"] for e in sub) / len(sub)
            out["n_%dhop" % h] = len(sub)
    return out


def strip_turns(episodes):
    return [{k: v for k, v in e.items() if k != "turns"} for e in episodes]


def format_transcript(e):
    lines = []
    for m in e["transcript"]:
        who = "ASSISTANT" if m["role"] == "assistant" else "USER/ENV "
        lines.append("%s: %s" % (who, m["content"]))
    lines.append("-> reference: %s | correct: %s | tool calls: %d (invalid: %d) | reward: %.2f"
                 % (e["reference"], e["correct"], e["tool_calls"], e["invalid"], e["reward"]))
    return "\n".join(lines)


# --------------------------------------------------------------------------
# 4. Language-model policy (generation without gradients)
# --------------------------------------------------------------------------
class LMPolicy:
    """Wraps the model as a policy. Generation never tracks gradients.
    sample=True : sample from softmax(logits / temperature)   (training rollouts)
    sample=False: greedy decoding                              (evaluation)
    Stops at <|im_end|> / end-of-text, at the first newline after some text,
    or after max_new_tokens."""

    def __init__(self, torch, model, tok, device, max_new_tokens, temperature):
        self.torch, self.model, self.tok, self.device = torch, model, tok, device
        self.max_new_tokens, self.temperature = max_new_tokens, temperature
        stop = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"),
                tok.convert_tokens_to_ids("<|endoftext|>")}
        self.stop_ids = set(i for i in stop if isinstance(i, int) and i >= 0)
        self.generated_tokens = 0

    def act(self, messages, sample):
        torch = self.torch
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_ids = list(self.tok(text, add_special_tokens=False)["input_ids"])
        gen, logps = [], []
        with torch.no_grad():
            out = self.model(input_ids=torch.tensor([prompt_ids], device=self.device), use_cache=True)
            past = out.past_key_values
            logits = out.logits[0, -1, :].float()
            for _ in range(self.max_new_tokens):
                if sample:
                    logp = torch.log_softmax(logits / self.temperature, dim=-1)
                    if bool(torch.isfinite(logp).any()):
                        nxt = int(torch.multinomial(logp.exp(), 1).item())
                    else:                                   # numerical safety net
                        nxt = int(torch.argmax(torch.nan_to_num(logits)).item())
                else:
                    logp = torch.log_softmax(logits, dim=-1)
                    nxt = int(torch.argmax(logits).item())
                gen.append(nxt)
                logps.append(float(logp[nxt].item()))
                if nxt in self.stop_ids:
                    break
                if "\n" in self.tok.decode(gen, skip_special_tokens=True).lstrip():
                    break
                out = self.model(input_ids=torch.tensor([[nxt]], device=self.device),
                                 past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits[0, -1, :].float()
        self.generated_tokens += len(gen)
        return self.tok.decode(gen, skip_special_tokens=True), prompt_ids, gen, logps


def turn_logprobs(torch, model, prompt_ids, gen_ids, temperature, device):
    """Recomputes, WITH gradients, the log-probabilities of the tokens the
    assistant generated in one turn. The prompt (system text, question, earlier
    turns, tool responses) is context only: no loss term is computed on it."""
    ids = torch.tensor([prompt_ids + gen_ids], device=device)
    logits = model(input_ids=ids).logits[0]                 # [T, vocab]
    P, G = len(prompt_ids), len(gen_ids)
    step_logits = logits[P - 1:P + G - 1].float() / temperature   # position i predicts token i+1
    logp = torch.log_softmax(step_logits, dim=-1)
    target = torch.tensor(gen_ids, device=device).unsqueeze(1)
    return logp.gather(1, target).squeeze(1)                 # [G]


# --------------------------------------------------------------------------
# 5. Evaluation, REINFORCE training, reporting
# --------------------------------------------------------------------------
def evaluate(policy, questions, db, domains, label):
    t0 = time.time()
    eps = [run_episode(policy.act, q, db, domains, sample=False) for q in questions]
    s = summarize(eps)
    print("[%s] accuracy %.1f%% (%d/%d) | avg tool calls %.2f | invalid requests %.1f%% | "
          "no final answer %d | avg reward %.3f | %.0fs"
          % (label, 100 * s["accuracy"], round(s["accuracy"] * s["n"]), s["n"], s["avg_tool_calls"],
             s["invalid_pct"], s["no_answer"], s["avg_reward"], time.time() - t0), flush=True)
    return s, eps


def train_reinforce(torch, model, policy, train_qs, db, domains, args, out_dir):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    rng = random.Random(STUDENT_ID + 2)
    baseline = None
    log_path = os.path.join(out_dir, "train_log.jsonl")
    rows = []
    t_start = time.time()
    with open(log_path, "w") as flog:
        for upd in range(1, args.updates + 1):
            # (a) rollouts: sampled from the current policy, no gradients
            batch = rng.sample(train_qs, min(args.batch, len(train_qs)))
            eps = [run_episode(policy.act, q, db, domains, sample=True) for q in batch]
            rewards = [e["reward"] for e in eps]
            mean_r = sum(rewards) / len(rewards)
            if baseline is None:
                baseline = mean_r                     # initialise with the first batch
            # (b) REINFORCE loss on assistant-generated tokens only
            opt.zero_grad(set_to_none=True)
            loss_val, n_tok, max_diff = 0.0, 0, 0.0
            for e in eps:
                adv = e["reward"] - baseline
                for prompt_ids, gen_ids, old_lp in e["turns"]:
                    if not gen_ids:
                        continue
                    lp = turn_logprobs(torch, model, prompt_ids, gen_ids, args.temperature, policy.device)
                    max_diff = max(max_diff, abs(float(lp.sum().item()) - sum(old_lp)))
                    loss = -(adv * lp.sum()) / len(eps)
                    loss.backward()
                    loss_val += float(loss.item())
                    n_tok += len(gen_ids)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(params, args.clip))
            skipped = grad_norm != grad_norm or grad_norm == float("inf")
            if skipped:
                opt.zero_grad(set_to_none=True)       # never apply a NaN/inf gradient
            opt.step()
            # (c) moving-average baseline, updated after it was used
            used_baseline = baseline
            baseline = args.ema * baseline + (1.0 - args.ema) * mean_r
            s = summarize(eps)
            row = {"update": upd, "mean_reward": round(mean_r, 4), "baseline": round(used_baseline, 4),
                   "batch_accuracy": round(s["accuracy"], 4), "avg_tool_calls": round(s["avg_tool_calls"], 3),
                   "invalid_pct": round(s["invalid_pct"], 2), "no_answer": s["no_answer"],
                   "loss": round(loss_val, 5), "grad_norm": round(grad_norm, 4) if not skipped else None,
                   "assistant_tokens": n_tok, "logp_recompute_max_abs_diff": round(max_diff, 5),
                   "elapsed_s": round(time.time() - t_start, 1)}
            rows.append(row)
            flog.write(json.dumps(row) + "\n")
            flog.flush()
            eta = (time.time() - t_start) / upd * (args.updates - upd)
            print("upd %3d/%d | reward %+.3f | baseline %+.3f | acc %.2f | tools %.2f | invalid %5.1f%% | "
                  "loss %+.4f | |g| %.3f | dlogp %.4f | ETA %.0fs"
                  % (upd, args.updates, mean_r, used_baseline, s["accuracy"], s["avg_tool_calls"],
                     s["invalid_pct"], loss_val, grad_norm, max_diff, eta), flush=True)
    with open(os.path.join(out_dir, "train_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def plot_training(rows, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:                      # plotting is optional
        print("plot skipped:", exc)
        return
    x = [r["update"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    ax[0].plot(x, [r["mean_reward"] for r in rows], alpha=0.5, label="batch mean reward")
    ax[0].plot(x, [r["baseline"] for r in rows], label="moving-average baseline")
    ax[0].set_title("Reward"); ax[0].set_xlabel("optimizer update"); ax[0].legend()
    ax[1].plot(x, [r["batch_accuracy"] for r in rows]); ax[1].set_ylim(-0.05, 1.05)
    ax[1].set_title("Batch answer accuracy (sampled)"); ax[1].set_xlabel("optimizer update")
    ax[2].plot(x, [r["avg_tool_calls"] for r in rows], label="avg tool calls")
    ax[2].plot(x, [r["invalid_pct"] / 100.0 * MAX_TOOL_CALLS for r in rows], alpha=0.6,
               label="invalid share (scaled to 0-4)")
    ax[2].set_title("Tool use"); ax[2].set_xlabel("optimizer update"); ax[2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "training_curve.png"), dpi=130)
    plt.close(fig)


def write_results(out_dir, before, after, eps_before, eps_after, cfg, train_before=None, train_after=None):
    def pct(x):
        return "%.1f%%" % (100 * x)

    L = ["# Assignment 3 - results (generated by a3_rl_agent.py)", "",
         "Model: %s | device: %s | seed: %d | prompt: %s" % (MODEL_NAME, cfg["device"], STUDENT_ID, cfg["prompt"]),
         "Decoding for both evaluations: greedy, max %d new tokens per turn." % cfg["max_new_tokens"], "",
         "| Metric | Before training | After training |", "| --- | --- | --- |",
         "| Answer accuracy | %s (%d/%d) | %s (%d/%d) |" % (
             pct(before["accuracy"]), round(before["accuracy"] * before["n"]), before["n"],
             pct(after["accuracy"]), round(after["accuracy"] * after["n"]), after["n"]),
         "| Average tool calls per question | %.2f | %.2f |" % (before["avg_tool_calls"], after["avg_tool_calls"]),
         "| Invalid tool requests (%% of requests) | %.1f%% | %.1f%% |" % (before["invalid_pct"], after["invalid_pct"]),
         "| Episodes without a final answer | %d | %d |" % (before["no_answer"], after["no_answer"]),
         "| Average reward | %.3f | %.3f |" % (before["avg_reward"], after["avg_reward"])]
    for h in (1, 2):
        k = "accuracy_%dhop" % h
        if k in before:
            L.append("| Accuracy, %d-hop questions (n=%d) | %s | %s |" % (h, before["n_%dhop" % h], pct(before[k]), pct(after[k])))
    if train_before and train_after:
        L.append("| Training questions, greedy: accuracy (n=%d) | %s | %s |" % (
            train_before["n"], pct(train_before["accuracy"]), pct(train_after["accuracy"])))
        L.append("| Training questions, greedy: average tool calls | %.2f | %.2f |" % (
            train_before["avg_tool_calls"], train_after["avg_tool_calls"]))
        L.append("| Training questions, greedy: invalid requests | %.1f%% | %.1f%% |" % (
            train_before["invalid_pct"], train_after["invalid_pct"]))
    n_table = len(L)
    L += ["", "## Per-question outcome (test set)", "",
          "| ID | hops | reference | before: answer (calls) | after: answer (calls) |", "| --- | --- | --- | --- | --- |"]
    for b, a in zip(eps_before, eps_after):
        L.append("| %s | %d | %s | %s %s (%d) | %s %s (%d) |" % (
            b["qid"], b["hops"], b["reference"],
            "OK" if b["correct"] else "X", str(b["answer"]).replace("|", "/")[:40], b["tool_calls"],
            "OK" if a["correct"] else "X", str(a["answer"]).replace("|", "/")[:40], a["tool_calls"]))
    ok = [e for e in eps_after if e["correct"]]
    bad = [e for e in eps_after if not e["correct"]]
    L += ["", "## One successful interaction (after training)", "", "```",
          format_transcript(ok[0]) if ok else "(no test question was answered correctly after training)", "```",
          "", "## One failed interaction (after training)", "", "```",
          format_transcript(bad[0]) if bad else "(no test question failed after training)", "```", ""]
    if not ok:
        okb = [e for e in eps_before if e["correct"]]
        L += ["## One successful interaction (before training, for reference)", "", "```",
              format_transcript(okb[0]) if okb else "(none before training either)", "```", ""]
    with open(os.path.join(out_dir, "results.md"), "w") as f:
        f.write("\n".join(L))
    print("\n" + "\n".join(L[:n_table]), flush=True)


# --------------------------------------------------------------------------
# 6. Self-test of everything that does not need the model
# --------------------------------------------------------------------------
def selftest():
    recs = build_database()
    assert recs == build_database(), "database must be deterministic"
    db = UniversityDB(recs)
    assert len(db.by_type("faculty")) == 10 and len(db.by_type("course")) == 10 and len(db.by_type("project")) == 5
    assert len(set(r["name"] for r in db.by_type("faculty"))) == 10
    assert any(c["title"] == "Machine Learning" for c in db.by_type("course"))
    train, test = build_questions(db)
    domains = answer_domains(db)
    assert len(train) == 30 and len(test) == 20
    allq = [q["question"] for q in train + test]
    assert len(set(allq)) == 50, "train and test questions must be disjoint"
    for q in train + test:
        assert q["answer"] in domains[q["domain"]], q

    def scripted(lines):
        def act(messages, sample):
            last_q = max(k for k, m in enumerate(messages) if m["content"].startswith("Question: "))
            i = sum(1 for m in messages[last_q:] if m["role"] == "assistant")
            return lines[min(i, len(lines) - 1)], [], [], []
        return act

    for style in ("v1", "v2"):
        set_prompt(style)
        msgs = initial_messages("x?")
        assert msgs[0]["role"] == "system" and msgs[-1]["content"] == "Question: x?"
        assert all(a["role"] != b["role"] for a, b in zip(msgs[1:], msgs[2:])), "roles must alternate"
        e = run_episode(scripted(test[0]["gold"]), test[0], db, domains, False)
        assert e["correct"] and e["transcript"][0]["content"].startswith("Question: ") and \
            len(e["transcript"]) == 2 * len(test[0]["gold"])
    demo_ids = set(re.findall(r"\b[FCP]\d\d\b", SYSTEM_PROMPT_V2 + " ".join(c for _, c in DEMOS_V2)))
    assert not (demo_ids & set(db.records)), "demonstration IDs must not exist in the database"

    for q in train + test:                       # oracle policy solves every question
        target = re.search(r'read_record\("(.+?)"\)', q["gold"][1]).group(1)
        query = re.search(r'search\("(.+?)"\)', q["gold"][0]).group(1)
        assert db.search_ids(query)[0] == target, (q["question"], db.search_ids(query))
        e = run_episode(scripted(q["gold"]), q, db, domains, False)
        n = len(q["gold"]) - 1
        assert e["correct"] and e["tool_calls"] == n and e["invalid"] == 0, q
        assert abs(e["reward"] - (1 - TOOL_PENALTY * n)) < 1e-9
    q = test[0]
    e = run_episode(scripted(["hello there"]), q, db, domains, False)      # never valid
    assert e["tool_calls"] == 4 and e["invalid"] == 4 and e["no_answer"] and abs(e["reward"] + 0.2) < 1e-9
    e = run_episode(scripted(['CALL read_record("Z99")', "ANSWER: nothing"]), q, db, domains, False)
    assert e["tool_calls"] == 1 and e["invalid"] == 1 and not e["correct"] and abs(e["reward"] + 0.05) < 1e-9
    e = run_episode(scripted(["ANSWER: " + q["answer"]]), q, db, domains, False)   # lucky guess, 0 calls
    assert e["correct"] and e["reward"] == 1.0
    e = run_episode(scripted(["ANSWER: " + ", ".join(domains[q["domain"]])]), q, db, domains, False)
    assert not e["correct"], "listing every candidate must not count as correct"
    assert parse_action('CALL search("Machine Learning")') == ("search", "Machine Learning")
    assert parse_action("call read_record(c03)\nextra") == ("read_record", "c03")
    assert parse_action("Answer:  Physics ") == ("answer", "Physics")
    assert parse_action("I think it is Physics")[0] == "invalid"
    assert parse_action("")[0] == "invalid"
    assert db.search("the of")[0] is False and db.search("zzzz") == (True, "No matching records.")
    assert is_correct("The department is Physics.", "Physics", domains["department"])
    assert not is_correct("Physics or Mathematics", "Physics", domains["department"])
    print("selftest OK: 25 records, 30 train + 20 test questions, all solvable within %d tool calls" % MAX_TOOL_CALLS)
    print("example question:", [q for q in train + test if "Machine Learning" in q["question"]][0]["question"])
    hops = lambda qs: (sum(q["hops"] == 1 for q in qs), sum(q["hops"] == 2 for q in qs))
    print("train 1-hop/2-hop:", hops(train), "| test 1-hop/2-hop:", hops(test))


# --------------------------------------------------------------------------
# 7. Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=100)
    ap.add_argument("--batch", type=int, default=8, help="episodes per optimizer update")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--temperature", type=float, default=1.0, help="sampling temperature of training rollouts")
    ap.add_argument("--ema", type=float, default=0.9, help="moving-average coefficient of the reward baseline")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--max_new_tokens", type=int, default=40)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--prompt", default="v2", choices=["v1", "v2"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny run to check that everything works")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    set_prompt(args.prompt)
    if args.out is None:
        args.out = "outputs_" + args.prompt + ("_smoke" if args.smoke else "")
    if args.smoke:
        args.updates, args.batch = 2, 2

    import warnings
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    import torch
    import transformers
    import peft
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    os.makedirs(args.out, exist_ok=True)
    random.seed(STUDENT_ID)
    torch.manual_seed(STUDENT_ID)
    device = args.device or ("cuda" if torch.cuda.is_available() else
                             "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
    print("device:", device, "| torch", torch.__version__, "| transformers", transformers.__version__,
          "| peft", peft.__version__, flush=True)

    # 1. environment
    records = build_database(STUDENT_ID)
    db = UniversityDB(records)
    train_qs, test_qs = build_questions(db, STUDENT_ID)
    domains = answer_domains(db)
    if args.smoke:
        test_qs = test_qs[:3]
    train_eval_qs = train_qs[:3] if args.smoke else train_qs
    with open(os.path.join(args.out, "database.json"), "w") as f:
        json.dump(records, f, indent=1)
    with open(os.path.join(args.out, "questions.json"), "w") as f:
        json.dump({"train": train_qs, "test": test_qs}, f, indent=1)

    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)
    model = model.float().to(device)          # float32 everywhere: stable gradients
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    policy = LMPolicy(torch, model, tok, device, args.max_new_tokens, args.temperature)
    cfg = dict(vars(args), device=device, model=MODEL_NAME, seed=STUDENT_ID,
               max_tool_calls=MAX_TOOL_CALLS, tool_penalty=TOOL_PENALTY,
               torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__)

    # 2. initial evaluation (base model, greedy)
    before, eps_before = evaluate(policy, test_qs, db, domains, "before training | test ")
    with open(os.path.join(args.out, "eval_before.json"), "w") as f:
        json.dump({"metrics": before, "episodes": strip_turns(eps_before)}, f, indent=1)
    train_before, eps_tb = evaluate(policy, train_eval_qs, db, domains, "before training | train")
    with open(os.path.join(args.out, "eval_train_before.json"), "w") as f:
        json.dump({"metrics": train_before, "episodes": strip_turns(eps_tb)}, f, indent=1)

    # 3. REINFORCE on LoRA parameters (lora_dropout=0 so that the recomputed
    #    probabilities are exactly those of the policy that generated the tokens)
    lora = LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.0, bias="none",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(model, lora)
    model.eval()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print("trainable LoRA parameters: %d of %d (%.3f%%)" % (n_train, n_all, 100.0 * n_train / n_all), flush=True)
    cfg["trainable_parameters"] = n_train
    policy.model = model
    policy.generated_tokens = 0
    t0 = time.time()
    rows = train_reinforce(torch, model, policy, train_qs, db, domains, args, args.out)
    cfg["training_seconds"] = round(time.time() - t0, 1)
    cfg["training_generated_tokens"] = policy.generated_tokens
    model.save_pretrained(os.path.join(args.out, "final_adapter"))
    plot_training(rows, args.out)

    # 4. final evaluation: same questions, same decoding settings
    after, eps_after = evaluate(policy, test_qs, db, domains, "after training  | test ")
    with open(os.path.join(args.out, "eval_after.json"), "w") as f:
        json.dump({"metrics": after, "episodes": strip_turns(eps_after)}, f, indent=1)
    train_after, eps_ta = evaluate(policy, train_eval_qs, db, domains, "after training  | train")
    with open(os.path.join(args.out, "eval_train_after.json"), "w") as f:
        json.dump({"metrics": train_after, "episodes": strip_turns(eps_ta)}, f, indent=1)
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=1)
    write_results(args.out, before, after, strip_turns(eps_before), strip_turns(eps_after), cfg,
                  train_before, train_after)
    try:
        shutil.copy(os.path.abspath(__file__), os.path.join(args.out, "a3_rl_agent.py"))
    except Exception:
        pass
    archive = shutil.make_archive("a3_" + os.path.basename(os.path.normpath(args.out)), "zip", args.out)
    print("\nall files are in '%s' and zipped as %s" % (args.out, archive), flush=True)


if __name__ == "__main__":
    sys.exit(main())
