"""Builders for small synthetic documents used by unit tests (never added to the corpus)."""

from nimbus.discovery import ManifestGroup
from nimbus.models import ParsedDocument

BRAND = "NIMBUSDESK  /  TEST DOC ND-TEST"
NOTICE = "Fictional training corpus | No real customers {n}"


def labels(status="Approved", version="2026.1", doc_type="sla", extra=""):
    lines = [f"Version {version} | Effective year 2026 | Region: EMEA | Plan: Enterprise",
             f"Document type: {doc_type} | Status: {status} | Owner: Test Owner"]
    if extra:
        lines.append(extra)
    return "\n".join(lines)


def page(n, body, status="Approved", version="2026.1", doc_type="sla", extra="", title=None):
    head = [BRAND, NOTICE.format(n=n)]
    if title:
        head.append(title)
    head.append(labels(status, version, doc_type, extra))
    return "\n".join(head) + "\n" + body


def doc(pages, path="service_agreements/test.pdf", doc_type="sla", group_id="service_agreements"):
    return ParsedDocument(source_path=path, group_id=group_id, document_type=doc_type,
                          sha256="0" * 64, parser="pypdf", pages=pages)


def group(parent_unit="section", doc_type="sla"):
    return ManifestGroup(
        group_id=f"{doc_type}s", folder=f"{doc_type}s", document_type=doc_type,
        parsing={"parser": "pypdf", "deterministic_rules": {
            "section_heading_regex": r"^\s*(?:#{1,6}\s+)?(\d+(?:\.\d+)+)\s+(.+)$"}},
        chunking={"parent_unit": parent_unit, "semantic_similarity_threshold": 0.5,
                  "llamaindex_child_tokens": 128},
    )


def write_text_pdf(path, pages):
    """Minimal text PDF writer (Helvetica, one line per text row); enough for pypdf to extract."""
    objects, kids = [], []
    font_id = 3
    for text in pages:
        lines = text.split("\n")
        stream = "BT /F1 10 Tf 40 800 Td 12 TL " + " ".join(
            "(" + ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") + ") Tj T*" for ln in lines) + " ET"
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        content_id = 3 + len(objects)
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents {content_id} 0 R "
                       f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>")
        kids.append(3 + len(objects))
    body = ["<< /Type /Catalog /Pages 2 0 R >>",
            f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"] + objects
    out, offsets = "%PDF-1.4\n", []
    for i, obj in enumerate(body, start=1):
        offsets.append(len(out.encode("latin-1")))
        out += f"{i} 0 obj\n{obj}\nendobj\n"
    xref = len(out.encode("latin-1"))
    out += f"xref\n0 {len(body) + 1}\n0000000000 65535 f \n" + "".join(f"{o:010d} 00000 n \n" for o in offsets)
    out += f"trailer\n<< /Size {len(body) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    path.write_bytes(out.encode("latin-1"))


SLA_P1 = """4.1 Availability and Response Targets
The monthly availability target is 99.9%. First-response targets are NOT resolution guarantees.
Priority First response target Coverage
P1 - service unavailable 60 minutes 24 hours / 7 days
P2 - degraded service 4 hours 24 hours / 7 days
P3 - general question 1 business day Business hours
4.2 Service-Credit Conditions
A customer may request a service credit when measured availability falls below the target.
Credits are applied to a future invoice and are capped at 20% of the monthly fee for ORG-000184."""

SLA_P2 = """A claim must be submitted within 15 calendar days after the end of the affected month. This continues
section 4.2 from the previous page. Credits are not paid as cash under any circumstances.
4.3 Eligible downtime and exclusions
Planned maintenance and customer-side configuration errors are excluded from eligible downtime.
Job JOB-000907 is an example reference and does not count as an outage."""


def build_mini_pack(root):
    """Two groups, three PDFs: an approved two-page SLA (table, cross-page 4.2, exclusion), an approved
    memo and a draft memo that the gate must quarantine. Includes a reference file for the SLA."""
    import json

    groups = [
        {"group_id": "service_agreements", "folder": "service_agreements", "document_type": "sla",
         "parsing": {"parser": "llamaparse", "deterministic_rules": {
             "section_heading_regex": r"^\s*(?:#{1,6}\s+)?(\d+(?:\.\d+)+)\s+(.+)$"}},
         "chunking": {"parent_unit": "section", "semantic_similarity_threshold": 0.5,
                      "llamaindex_child_tokens": 128}},
        {"group_id": "internal_memos", "folder": "internal_memos", "document_type": "memo",
         "parsing": {"parser": "pypdf"}, "chunking": {"parent_unit": "document"}},
    ]
    (root / "service_agreements").mkdir(parents=True)
    (root / "internal_memos").mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps({"groups": groups}), encoding="utf-8")
    sla_pages = [page(1, SLA_P1, title="Enterprise SLA - APAC"), page(2, SLA_P2)]
    write_text_pdf(root / "service_agreements" / "enterprise-sla-apac-2026.pdf", sla_pages)
    for name, status in (("routing-memo-2026.pdf", "Approved"), ("pilot-draft-2026.pdf", "Draft - not approved")):
        write_text_pdf(root / "internal_memos" / name, [
            page(1, "1.1 Purpose\nRoute P1 tickets to the on-call lead. Do NOT promise a cash refund.",
                 status=status, doc_type="memo"),
            page(2, "1.2 Escalation\nEscalate with the case reference and the organization ID.",
                 status=status, doc_type="memo")])
    reference = {"documents": [{"source_file": "service_agreements/enterprise-sla-apac-2026.pdf",
                                "pages": [{"page": n, "original_text": text}
                                          for n, text in enumerate([SLA_P1, SLA_P2], start=1)]}]}
    (root / "reference_originals.json").write_text(json.dumps(reference), encoding="utf-8")
    return root
