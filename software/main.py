from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Literal, Dict, Tuple, Set
import re
import os
import uvicorn

try:
    from openai import OpenAI
except Exception:
    OpenAI = None  # type: ignore


app = FastAPI(title="SpecCheckAI")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

IssueType = Literal["Ambiguity", "Incompleteness", "Inconsistency", "Testability"]


class Requirement(BaseModel):
    id: str
    raw_text: str
    type: str
    improved_text: Optional[str] = None


class Issue(BaseModel):
    id: str
    requirement_id: str
    issue_type: IssueType
    description: str


class AnalyzeRequest(BaseModel):
    srs_text: str


class Summary(BaseModel):
    requirements: int
    issues: int
    ambiguity: int
    incompleteness: int
    inconsistency: int
    testability: int


class StandardNote(BaseModel):
    requirement_id: str
    standard: str = "ISO/IEC/IEEE 29148"
    quality_attributes: List[str] = Field(default_factory=list)
    rationale: str


class AnalyzeResponse(BaseModel):
    requirements: List[Requirement]
    issues: List[Issue]
    summary: Summary
    standards: List[StandardNote] = Field(default_factory=list)


class LLMIssue(BaseModel):
    issue_type: IssueType
    description: str


class LLMRequirementReview(BaseModel):
    issues: List[LLMIssue] = Field(default_factory=list)
    improved_text: Optional[str] = None
    quality_attributes: List[str] = Field(default_factory=list)
    rationale: Optional[str] = None


class LLMInconsistencyItem(BaseModel):
    requirement_ids: List[str] = Field(min_length=2)
    description: str


class LLMDocumentConsistency(BaseModel):
    inconsistencies: List[LLMInconsistencyItem] = Field(default_factory=list)


AMBIGUOUS_WORDS = [
    "fast",
    "quick",
    "user-friendly",
    "easy",
    "intuitive",
    "efficient",
    "robust",
    "secure",
    "as soon as possible",
    "soon",
    "flexible",
    "acceptable",
    "very",
]

NON_TESTABLE_PHRASES = [
    "as much as possible",
    "where appropriate",
    "if necessary",
    "when needed",
    "etc",
    "may",
    "might",
]

FUNCTIONAL_KEYWORDS = ["shall", "must", "will", "should"]
NON_FUNCTIONAL_KEYWORDS = [
    "performance",
    "response time",
    "availability",
    "usability",
    "security",
    "reliability",
]

TERMINOLOGY_SETS: List[Set[str]] = [
    {"user", "customer"},
    {"admin", "administrator"},
    {"account", "profile"},
]


def classify_requirement(text: str) -> str:
    lower = text.lower()
    if any(k in lower for k in NON_FUNCTIONAL_KEYWORDS):
        return "Non-Functional"
    if "shall not" in lower or "must not" in lower:
        return "Constraint"
    if any(k in lower for k in FUNCTIONAL_KEYWORDS):
        return "Functional"
    return "Uncategorized"


def split_into_requirements(srs_text: str) -> List[str]:
    lines = [l.strip() for l in srs_text.splitlines() if l.strip()]
    if len(lines) > 1:
        return lines
    return [s.strip() for s in re.split(r"[.!?]\s+", srs_text) if s.strip()]


def improve_requirement_rule_based(text: str) -> str:
    improved = text.strip()
    replacements = {
        "fast": "within 2 seconds under normal operating conditions",
        "quick": "within 2 seconds under normal operating conditions",
        "user-friendly": "with a System Usability Scale (SUS) score of at least 80",
        "easy to use": "with a maximum of 3 steps to complete the primary task",
        "secure": "using TLS 1.2+ and role-based access control",
        "as soon as possible": "within 60 seconds of the triggering event",
        "acceptable": "within agreed performance thresholds (e.g., P95 ≤ 2s)",
    }
    for vague, concrete in replacements.items():
        improved = re.sub(re.escape(vague), concrete, improved, flags=re.IGNORECASE)
    improved = re.sub(r"\bshould\b", "shall", improved, flags=re.IGNORECASE)
    return improved


def detect_issues_rule_based(req_id: str, text: str) -> List[Issue]:
    issues: List[Issue] = []
    lower = text.lower()

    for word in AMBIGUOUS_WORDS:
        if word in lower:
            issues.append(
                Issue(
                    id="",
                    requirement_id=req_id,
                    issue_type="Ambiguity",
                    description=f'Contains ambiguous term "{word}".',
                )
            )

    for phrase in NON_TESTABLE_PHRASES:
        if re.search(rf"\b{re.escape(phrase)}\b", lower):
            issues.append(
                Issue(
                    id="",
                    requirement_id=req_id,
                    issue_type="Testability",
                    description=f'Contains non-testable phrase "{phrase}".',
                )
            )

    if ("shall" in lower or "should" in lower) and not re.search(
        r"\b\d+(\.\d+)?\s*(ms|s|sec|secs|seconds|%|users|rps|req/s|requests|minutes|min|hours|h)?\b",
        lower,
    ):
        issues.append(
            Issue(
                id="",
                requirement_id=req_id,
                issue_type="Incompleteness",
                description="No explicit measurable or numeric constraint detected.",
            )
        )

    for group in TERMINOLOGY_SETS:
        found = [t for t in group if re.search(rf"\b{re.escape(t)}\b", lower)]
        if len(found) > 1:
            issues.append(
                Issue(
                    id="",
                    requirement_id=req_id,
                    issue_type="Inconsistency",
                    description=f'Inconsistent terminology within requirement: {", ".join(sorted(set(found)))}.',
                )
            )

    if re.search(r"\bshall\b", lower) and re.search(r"\bshould\b|\bmay\b|\bmight\b", lower):
        issues.append(
            Issue(
                id="",
                requirement_id=req_id,
                issue_type="Testability",
                description='Mixed modal verbs (e.g., "shall" with "should/may/might") reduce verifiability.',
            )
        )

    return issues


def detect_doc_level_terminology_inconsistency(requirements: List[Requirement]) -> List[Issue]:
    issues: List[Issue] = []
    doc_text = " ".join([r.raw_text for r in requirements]).lower()

    for group in TERMINOLOGY_SETS:
        present = [t for t in group if re.search(rf"\b{re.escape(t)}\b", doc_text)]
        if len(present) > 1:
            first_req = None
            for r in requirements:
                if any(re.search(rf"\b{re.escape(t)}\b", r.raw_text.lower()) for t in present):
                    first_req = r.id
                    break
            if first_req is None:
                first_req = requirements[0].id if requirements else "R1"

            issues.append(
                Issue(
                    id="",
                    requirement_id=first_req,
                    issue_type="Inconsistency",
                    description=f'Inconsistent terminology across document: {", ".join(sorted(set(present)))}. Prefer one term consistently.',
                )
            )

    return issues


def build_summary(requirements: List[Requirement], issues: List[Issue]) -> Summary:
    a = sum(1 for i in issues if i.issue_type == "Ambiguity")
    ic = sum(1 for i in issues if i.issue_type == "Incompleteness")
    is_ = sum(1 for i in issues if i.issue_type == "Inconsistency")
    t = sum(1 for i in issues if i.issue_type == "Testability")
    return Summary(
        requirements=len(requirements),
        issues=len(issues),
        ambiguity=a,
        incompleteness=ic,
        inconsistency=is_,
        testability=t,
    )


def get_openai_client() -> Optional["OpenAI"]:
    if OpenAI is None:
        return None
    if not os.getenv("OPENAI_API_KEY"):
        return None
    return OpenAI()


def dedupe_issues(existing: List[Issue], new_issues: List[Issue]) -> List[Issue]:
    seen: set[Tuple[str, str, str]] = set(
        (i.requirement_id, i.issue_type, i.description.strip().lower()) for i in existing
    )
    out = list(existing)
    for i in new_issues:
        key = (i.requirement_id, i.issue_type, i.description.strip().lower())
        if key not in seen:
            seen.add(key)
            out.append(i)
    return out


def llm_review_requirement(client: "OpenAI", req_text: str) -> LLMRequirementReview:
    model = os.getenv("OPENAI_MODEL", "gpt-5.2")
    resp = client.responses.parse(
        model=model,
        input=[
            {
                "role": "system",
                "content": (
                    "You are SpecCheckAI, a requirements quality reviewer. "
                    "Analyze ONE requirement for: Ambiguity, Incompleteness, Inconsistency, Testability. "
                    "Return STRICT JSON with: "
                    "{issues:[{issue_type,description}], improved_text, quality_attributes, rationale}. "
                    "quality_attributes must be a list chosen from: "
                    "['Unambiguous','Complete','Consistent','Verifiable','Feasible','Necessary','Traceable']. "
                    "rationale must be 1-2 short sentences referencing those attributes. "
                    "improved_text should be clear and testable, using 'shall' where appropriate."
                ),
            },
            {"role": "user", "content": req_text},
        ],
        text_format=LLMRequirementReview,
        temperature=0.2,
    )
    return resp.output_parsed


def llm_doc_consistency(client: "OpenAI", reqs: List[Requirement]) -> LLMDocumentConsistency:
    model = os.getenv("OPENAI_MODEL", "gpt-5.2")
    payload = "\n".join([f"{r.id}: {r.raw_text}" for r in reqs])
    resp = client.responses.parse(
        model=model,
        input=[
            {
                "role": "system",
                "content": (
                    "Check the set of requirements for cross-requirement inconsistencies only: "
                    "terminology mismatches, contradictions, incompatible constraints. "
                    "Return STRICT JSON with: {inconsistencies:[{requirement_ids,description}]}. "
                    "requirement_ids must include at least 2 ids."
                ),
            },
            {"role": "user", "content": payload},
        ],
        text_format=LLMDocumentConsistency,
        temperature=0.2,
    )
    return resp.output_parsed


class ExtractorAgent:
    def extract(self, srs_text: str) -> List[str]:
        return split_into_requirements(srs_text)


class CheckerAgent:
    def check_rule_based(self, requirements: List[Requirement]) -> List[Issue]:
        issues: List[Issue] = []
        for r in requirements:
            issues = dedupe_issues(issues, detect_issues_rule_based(r.id, r.raw_text))
        issues = dedupe_issues(issues, detect_doc_level_terminology_inconsistency(requirements))
        return issues


class StandardsAgent:
    def rewrite_rule_based(self, raw_text: str, has_issues: bool) -> Optional[str]:
        return improve_requirement_rule_based(raw_text) if has_issues else None

    def review_with_llm(self, client: "OpenAI", req: Requirement) -> LLMRequirementReview:
        return llm_review_requirement(client, req.raw_text)

    def consistency_with_llm(self, client: "OpenAI", reqs: List[Requirement]) -> LLMDocumentConsistency:
        return llm_doc_consistency(client, reqs)


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze_srs(payload: AnalyzeRequest):
    extractor = ExtractorAgent()
    checker = CheckerAgent()
    standards_agent = StandardsAgent()

    raw_reqs = extractor.extract(payload.srs_text)

    requirements: List[Requirement] = []
    for idx, raw in enumerate(raw_reqs, start=1):
        req_id = f"R{idx}"
        req_type = classify_requirement(raw)
        requirements.append(Requirement(id=req_id, raw_text=raw.strip(), type=req_type))

    issues: List[Issue] = checker.check_rule_based(requirements)

    has_issue_by_req: Dict[str, bool] = {}
    for it in issues:
        has_issue_by_req[it.requirement_id] = True

    for r in requirements:
        r.improved_text = standards_agent.rewrite_rule_based(r.raw_text, has_issue_by_req.get(r.id, False))

    standards_notes: List[StandardNote] = []
    client = get_openai_client()

    if client is not None:
        try:
            llm_improved_map: Dict[str, Optional[str]] = {}

            for r in requirements:
                parsed = standards_agent.review_with_llm(client, r)

                llm_issues = [
                    Issue(
                        id="",
                        requirement_id=r.id,
                        issue_type=i.issue_type,
                        description=i.description,
                    )
                    for i in parsed.issues
                ]
                issues = dedupe_issues(issues, llm_issues)

                if parsed.improved_text and parsed.improved_text.strip():
                    llm_improved_map[r.id] = parsed.improved_text.strip()

                if parsed.rationale and parsed.rationale.strip():
                    standards_notes.append(
                        StandardNote(
                            requirement_id=r.id,
                            quality_attributes=[qa.strip() for qa in (parsed.quality_attributes or []) if qa.strip()],
                            rationale=parsed.rationale.strip(),
                        )
                    )

            for r in requirements:
                if llm_improved_map.get(r.id):
                    r.improved_text = llm_improved_map[r.id]

            doc_cons = standards_agent.consistency_with_llm(client, requirements)
            cross_issues: List[Issue] = []
            for item in doc_cons.inconsistencies:
                if not item.requirement_ids or len(item.requirement_ids) < 2:
                    continue
                rid = item.requirement_ids[0]
                desc = (item.description or "").strip()
                if rid and desc:
                    cross_issues.append(
                        Issue(
                            id="",
                            requirement_id=rid,
                            issue_type="Inconsistency",
                            description=f'Cross-requirement inconsistency involving {", ".join(item.requirement_ids)}: {desc}',
                        )
                    )
            issues = dedupe_issues(issues, cross_issues)

        except Exception:
            pass

    for i, issue in enumerate(issues, start=1):
        issue.id = f"I{i}"

    summary = build_summary(requirements, issues)
    return AnalyzeResponse(requirements=requirements, issues=issues, summary=summary, standards=standards_notes)


static_dir = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/", include_in_schema=False)
async def root(request: Request):
    return FileResponse(os.path.join(static_dir, "index.html"))


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
