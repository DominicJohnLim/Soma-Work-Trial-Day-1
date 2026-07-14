"""The deterministic universe.

This file is the single source of truth. Facts live here, in code. The LLM only
renders the natural-language surface of each RECORD around the facts listed for it;
it never invents facts. ANSWER_KEY (entities/facts/conflicts/gold questions) is
derived from the structures below by build_key.py with no model in the loop.

Reliability tiers: A (highest, first-party formal/confirmed) .. E (lowest, ASR/noisy).
"""

from dataclasses import dataclass, field


# --- dataclasses -------------------------------------------------------------

@dataclass
class Entity:
    canonical: str
    type: str                       # company | person | firm
    aliases: list[str] = field(default_factory=list)
    former_names: list[str] = field(default_factory=list)
    email: str = ""                 # canonical address for a person, on their OWN org's domain


@dataclass
class RecordSpec:
    """One source document to generate. `facts` are the ONLY facts the LLM may state."""
    record_id: str                  # legible filename stem, e.g. "01_email_okafor-cirrus-intro"
    spec_id: str                    # semantic slug, for provenance
    date: str                       # ISO-8601 date the record is dated
    source_type: str                # email | dealnote | whatsapp | ... (drives file ext)
    who: str                        # sender/recipient/participants
    facts: list[str]                # exact facts to include; nothing factual beyond these
    style: str                      # format + messiness instructions
    reliability_tier: str           # A..E
    # Email records only: headers are templated deterministically from these (names key into EMAILS).
    email_from: str = ""
    email_to: list[str] = field(default_factory=list)
    subject: str = ""


@dataclass
class Fact:
    """An atomic ground-truth claim, tied to the records that support it."""
    id: str
    subject: str
    attribute: str
    value: str
    supporting_record_ids: list[str]
    reliability_tier: str
    confidence: float


@dataclass
class Conflict:
    attribute: str
    fact_ids: list[str]             # the conflicting facts
    likely_current: str             # which fact id is likely-current
    why: str


@dataclass
class GoldQuestion:
    question: str
    expected_answer: str
    expected_support: list[str]     # record_ids
    unanswerable: bool
    type: str                       # alias|multi_hop|conflict|unanswerable|temporal|simple|follow_up|false_merge


# File extension per source type. Doc-like formats render as markdown; raw text streams as .txt.
EXT_BY_SOURCE = {
    "email": "md",
    "dealnote": "md",
    "founderupdate": "md",
    "investmentmemo": "md",
    "partnermeeting": "md",
    "boardupdate": "md",
    "termsheet": "md",
    "pressrelease": "md",
    "referencecall": "md",
    "whatsapp": "txt",
    "sms": "txt",
    "slack": "txt",
    "voicememo": "txt",
    "calltranscript": "txt",
    "crmnote": "txt",
    "linkedindm": "txt",
    "calendarinvite": "txt",
}


# --- entities ----------------------------------------------------------------

ENTITIES = [
    Entity("Nimbus Robotics", "company",
           aliases=["Nimbus", "Nimbus Robotics, Inc.", "Nimbus Robotics Inc"],
           former_names=["Cirrus Automation", "Cirrus"]),
    Entity("Helio Health", "company",
           aliases=["Helio", "HelioHealth", "Helio Health Inc."]),
    Entity("Helios Bio", "company"),  # decoy: near-identical name, must NOT merge with Helio Health
    Entity("Quorum", "company",
           aliases=["Quorum Financial", "Quorum Inc."]),
    Entity("Tessera", "company", aliases=["Tessera Inc.", "Tessera AI"]),
    Entity("Kestrel", "company", aliases=["Kestrel Inc."]),
    Entity("Meridian", "firm", aliases=["Meridian Ventures", "meridian.vc"]),
    Entity("Acacia Ventures", "firm"),
    Entity("Okafor Angels", "firm"),
    Entity("MedTrust", "firm"),
    Entity("Redwood Capital", "firm"),
    Entity("Marcus Reyes", "person", email="marcus@nimbusrobotics.com"),
    Entity("Dr. Priya Nair", "person", aliases=["Priya Nair", "Priya"], email="priya@heliohealth.com"),
    Entity("Sam Adeyemi", "person", email="sam@quorum.co"),
    Entity("Lena Fischer", "person", email="lena@quorum.co"),
    Entity("Jane Okafor", "person", email="jane@okaforangels.com"),
    Entity("Ravi Menon", "person", email="ravi@foundershed.co"),
    Entity("Thomas Vaughn", "person", email="thomas@heliosbio.com"),
    Entity("Nadia Osei", "person", email="nadia@tessera.dev"),
    # Name-trap: a SECOND "Priya" at a DIFFERENT company/domain -- must NOT merge with Dr. Priya Nair.
    Entity("Priya Shah", "person", aliases=["Priya"], email="priya@kestrel.io"),
]


# Canonical email map: exactly one address per participant, on their OWN org's domain --
# never another named entity's. Used to template email headers deterministically. Meridian's
# own team (Dan, Alex) and the deals inbox are not entities, so they are added here.
EMAILS = {e.canonical: e.email for e in ENTITIES if e.type == "person" and e.email}
EMAILS.update({
    "Dan": "dan@meridian.vc",
    "Alex": "alex@meridian.vc",
    "deals inbox": "deals@meridian.vc",
})


# --- records (the source documents) ------------------------------------------
# record_id = "{seq:02d}_{source_type}_{slug}": legible, unique, sortable. The seq prefix
# fixes deterministic order; dates are intentionally NOT in id order. record_id IS the
# citation id used everywhere (facts, gold questions, conflicts, manifest, answer_key).

RECORDS = [
    RecordSpec(
        "01_email_okafor-cirrus-intro", "nimbus_intro_okafor", "2024-01-15", "email",
        "From Jane Okafor (Okafor Angels) to deals@meridian.vc",
        [
            "Jane Okafor is making a warm intro to a startup called Cirrus Automation.",
            "Cirrus Automation builds autonomous mobile robots (AMRs) for warehouses.",
            "The founder is Marcus Reyes, formerly of Boston Dynamics.",
            "The company is pre-Series-A.",
            "Jane offers to make a warm introduction to Marcus.",
        ],
        "Polished intro email, professional and warm tone.",
        "B",
        email_from="Jane Okafor", email_to=["deals inbox"],
        subject="Warm intro: Cirrus Automation (warehouse AMRs)",
    ),
    RecordSpec(
        "02_dealnote_nimbus-first-call", "nimbus_first_call", "2024-01-22", "dealnote",
        "Meridian internal note by Dan",
        [
            "First call with Marcus Reyes of Cirrus Automation.",
            "They build AMRs for warehouse fulfillment.",
            "Traction: 1 paid pilot and 1 signed LOI.",
            "Team is about 12 people.",
            "Marcus mentioned they may rebrand because 'Cirrus' is too close to a competitor's name.",
        ],
        "Terse internal markdown deal note (headings/bullets). First-person, Meridian's own notes.",
        "B",
    ),
    RecordSpec(
        "03_email_nimbus-rebrand", "nimbus_rebrand", "2024-03-05", "email",
        "From Marcus Reyes to Meridian",
        [
            "Cirrus Automation has rebranded and is now Nimbus Robotics, Inc.",
            "The new domain is nimbusrobotics.com.",
            "Same team and same product; only the name and brand changed.",
        ],
        "Announcement email. Upbeat but professional.",
        "A",
        email_from="Marcus Reyes", email_to=["Dan", "Alex"],
        subject="We've rebranded: Cirrus Automation is now Nimbus Robotics",
    ),
    RecordSpec(
        "04_whatsapp_nimbus-seriesa-kickoff", "nimbus_seriesa_kickoff", "2024-04-02", "whatsapp",
        "WhatsApp between Marcus Reyes and Dan (Meridian)",
        [
            "Marcus is kicking off the Series A.",
            "He says they are raising $12M and targeting a Q2 close.",
            "He wants Meridian in the round.",
        ],
        "WhatsApp chat log with '[dd/mm/yyyy, hh:mm]' timestamp lines, emojis, terse and casual.",
        "D",  # conflict source A on round size ($12M targeted)
    ),
    RecordSpec(
        "05_email_nimbus-seriesa-update", "nimbus_seriesa_update", "2024-05-10", "email",
        "From Marcus Reyes to Meridian",
        [
            "Series A update: Acacia Ventures is leading the round.",
            "The valuation is $60M post-money.",
            "There is room earmarked for Meridian in the round.",
        ],
        "Concise founder update email.",
        "A",
        email_from="Marcus Reyes", email_to=["Dan", "Alex"],
        subject="Series A update",
    ),
    RecordSpec(
        "06_founderupdate_nimbus-close", "nimbus_founder_update", "2024-06-01", "founderupdate",
        "Founder investor update from Marcus Reyes",
        [
            "Nimbus has closed its $9.5M Series A, led by Acacia Ventures.",
            "Okafor Angels and Meridian also participated.",
            "Headcount is now in the low 30s.",
            "They signed their 2nd and 3rd customers, both national 3PLs.",
            "Their fleet software now coordinates 200+ robots.",
        ],
        "Markdown investor-newsletter format, first-person, mildly promotional but factual.",
        "B",  # conflict source B ($9.5M closed) -- more recent, first-party, likely-current
    ),
    RecordSpec(
        "07_voicememo_nimbus-headcount", "nimbus_voicememo", "2024-06-15", "voicememo",
        "Meridian voice memo, auto-transcribed (solo, note-to-self)",
        [
            "Headcount is around forty, maybe high thirties -- the speaker is unsure.",
            "A second facility is going live in Texas next quarter.",
            "Marcus floated a possible bridge round later in the year, but nothing concrete.",
        ],
        "Disfluent ASR transcript: filler words ('uh', 'I think', 'like'), no reliable punctuation, "
        "run-on, no timestamps. Clearly noisy machine transcription.",
        "E",
    ),
    RecordSpec(
        "08_email_helio-intro-menon", "helio_intro_menon", "2024-02-10", "email",
        "From Ravi Menon to Meridian",
        [
            "Ravi Menon is introducing a company called Helio Health.",
            "The founder is Dr. Priya Nair, formerly of Epic.",
            "Helio Health builds scheduling and patient-intake SaaS for outpatient clinics.",
        ],
        "Intro email. Warm, professional.",
        "B",
        email_from="Ravi Menon", email_to=["Dan", "Alex"],
        subject="Intro: Helio Health (founder Dr. Priya Nair)",
    ),
    RecordSpec(
        "09_dealnote_helio-diligence", "helio_diligence", "2024-02-20", "dealnote",
        "Meridian internal note by Dan",
        [
            "Diligence call with Helio Health (written 'HelioHealth' in one place).",
            "120 clinics are live on the product.",
            "ARR is $1.2M.",
            "Growth is about 15% month-over-month.",
            "Net revenue retention (NRR) is about 118%.",
            "Sales are founder-led.",
        ],
        "Internal markdown deal note, bullets, Meridian's own diligence notes.",
        "B",
    ),
    RecordSpec(
        "10_email_helios-bio-pass", "helios_bio_pass", "2024-03-01", "email",
        "Meridian internal email from Dan",
        [
            "Meridian is passing on Helios Bio (founder Thomas Vaughn).",
            "Helios Bio is a preclinical oncology biotech based in San Diego.",
            "This note explicitly states Helios Bio is NOT the same company as Helio Health -- "
            "it is just a confusing name collision.",
        ],
        "Internal email. Clear, decisive pass rationale.",
        "A",
        email_from="Dan", email_to=["Alex"],
        subject="Passing on Helios Bio (not the same as Helio Health)",
    ),
    RecordSpec(
        "11_whatsapp_helio-medtrust", "helio_medtrust", "2024-04-18", "whatsapp",
        "WhatsApp between Dr. Priya Nair and Dan (Meridian)",
        [
            "Helio signed a partnership with MedTrust.",
            "The partnership rolls Helio out to 40 more clinics.",
            "Priya says this should push them past 150 clinics by summer.",
        ],
        "WhatsApp chat lines with timestamps and a couple of emojis, casual.",
        "D",  # multi-hop: 120 (R09) + 40 (here) = 160
    ),
    RecordSpec(
        "12_dealnote_quorum-firstnote", "quorum_dealnote", "2024-01-30", "dealnote",
        "Meridian internal note by Alex",
        [
            "Quorum Financial (goes by 'Quorum') builds treasury / cash-management SaaS for SMBs.",
            "Founder and CEO is Sam Adeyemi, formerly of Stripe and Brex.",
            "ARR is about $400K.",
            "The company is seed-stage.",
        ],
        "Internal markdown deal note, bullets, Meridian's own notes.",
        "B",
    ),
    RecordSpec(
        "13_email_quorum-leadership", "quorum_leadership", "2024-05-20", "email",
        "From Sam Adeyemi to Meridian",
        [
            "Leadership update: Lena Fischer is joining Quorum as CEO.",
            "Sam Adeyemi is moving to CTO.",
            "Lena is now the main point of contact.",
        ],
        "Professional leadership-change announcement email.",
        "A",  # temporal pivot: CEO changes on this date
        email_from="Sam Adeyemi", email_to=["Dan", "Alex"],
        subject="Quorum leadership update",
    ),
    RecordSpec(
        "14_whatsapp_quorum-seed-ext", "quorum_seed_ext", "2024-06-10", "whatsapp",
        "WhatsApp between Lena Fischer and Alex (Meridian)",
        [
            "Lena Fischer introduces herself; Sam connected them.",
            "Quorum is doing a seed extension of about $3M.",
            "The round is mostly existing investors.",
            "Lena will send a deck.",
        ],
        "WhatsApp chat lines with timestamps and light emoji, friendly first contact.",
        "D",
    ),
    RecordSpec(
        "15_email_nimbus-alloc-fwd", "nimbus_alloc_fwd", "2024-05-15", "email",
        "Marcus Reyes to Dan, forwarded internally at Meridian",
        [
            "Confirms Meridian's $1.5M allocation in the Nimbus Series A.",
            "Confirms Meridian gets pro-rata rights.",
            "Confirms a board observer seat for Meridian.",
        ],
        "Forwarded email thread with realistic nested quoting: a '>' reply chain and "
        "'On <date>, <person> wrote:' lines, so the quoted history is later strippable. "
        "Include the forward header (---------- Forwarded message ----------).",
        "A",
        email_from="Marcus Reyes", email_to=["Dan"],
        subject="Re: Nimbus Series A - final terms confirmation",
    ),
    RecordSpec(
        "16_calltranscript_nimbus-terms", "nimbus_call_transcript", "2024-05-28", "calltranscript",
        "Multi-speaker call: Marcus Reyes, Dan, Alex",
        [
            "Marcus reiterates Acacia Ventures is leading and the target is $9.5M.",
            "Meridian's board observer seat is confirmed on the call.",
            "The second facility in Texas is discussed.",
        ],
        "Gong/Zoom-style multi-speaker transcript: speaker labels, timestamps per turn, "
        "and exactly one '[inaudible]' marker. Natural spoken cadence.",
        "C",
    ),
    RecordSpec(
        "17_slack_helio-cac-question", "helio_slack_cac", "2024-03-20", "slack",
        "Internal Meridian Slack thread (Dan, Alex)",
        [
            "The thread debates Helio's founder-led sales motion.",
            "Someone notes 'ARR was $1.2M last we heard'.",
            "Someone ASKS whether we know Helio's CAC -- and the answer is that we do not; "
            "CAC is never stated. Do NOT invent a CAC number.",
        ],
        "Informal threaded Slack: short messages, handles, casual tone. The CAC question is "
        "left unanswered on purpose.",
        "C",
    ),
    RecordSpec(
        "18_sms_quorum-deck", "quorum_sms", "2024-06-12", "sms",
        "SMS from Lena Fischer to Alex",
        [
            "Lena says the deck was sent.",
            "She asks Alex to let her know good times to chat this week.",
        ],
        "Very short, context-poor SMS. One or two lines.",
        "D",
    ),
    RecordSpec(
        "19_crmnote_quorum", "quorum_crm", "2024-06-05", "crmnote",
        "Meridian Affinity CRM record for Quorum",
        [
            "Company: Quorum Financial.",
            "Stage: Seed extension.",
            "Owner: Alex.",
            "CEO: Lena Fischer (reflects the post-change leadership).",
            "Last touch: 2024-06-10.",
            "Next step: review deck.",
        ],
        "Semi-structured CRM note as terse 'Field: value' lines. No prose paragraphs.",
        "B",
    ),
    RecordSpec(
        "20_investmentmemo_nimbus", "nimbus_ic_memo", "2024-06-20", "investmentmemo",
        "Meridian internal IC (investment committee) memo on Nimbus",
        [
            "Recommends investing $1.5M in the Nimbus Robotics Series A.",
            "Notes Acacia Ventures is the lead investor.",
            "Notes the round is $9.5M.",
            "Notes the valuation is $60M post-money.",
            "Notes Meridian secures a board observer seat.",
            "Notes Nimbus was formerly Cirrus Automation (recent rebrand).",
            "Includes a risks section (e.g. hardware capital intensity, competition, execution).",
        ],
        "Formal internal markdown IC memo: sections like Summary / Recommendation / Company / "
        "Deal Terms / Risks. Structured and sober.",
        "A",
    ),

    # --- expansion: new companies Tessera & Kestrel + more formats + harder cases ---

    RecordSpec(
        "21_linkedindm_tessera-intro", "tessera_intro", "2024-07-08", "linkedindm",
        "LinkedIn DM from Nadia Osei (Tessera) to Dan (Meridian)",
        [
            "Nadia Osei is the founder and CEO of Tessera; she was previously at Databricks.",
            "Tessera builds real-time vector-search / retrieval infrastructure for enterprise AI teams.",
            "Tessera is starting to raise a Series B and Nadia would like to connect with Meridian.",
        ],
        "Short LinkedIn/X-style direct message: casual-professional, a few short lines, first person. "
        "Refer to people by name only; do NOT write any email addresses.",
        "C",
    ),
    RecordSpec(
        "22_partnermeeting_tessera-diligence", "tessera_partnermeeting", "2024-07-22", "partnermeeting",
        "Meridian partner-meeting notes (Dan, Alex) on Tessera",
        [
            "Tessera builds real-time vector-search / retrieval infrastructure for enterprise AI.",
            "Founder and CEO is Nadia Osei (ex-Databricks).",
            "Tessera has 8 enterprise customers.",
            "ARR is about $2.1M.",
            "Tessera is running a Series B process.",
        ],
        "Internal Meridian partner-meeting notes in markdown: a short agenda-style heading and terse "
        "first-person bullets. Our own notes. State only the listed facts; add no other metrics.",
        "B",
    ),
    RecordSpec(
        "23_boardupdate_tessera-seriesb-close", "tessera_boardupdate", "2024-10-18", "boardupdate",
        "Quarterly board update from Nadia Osei (Tessera)",
        [
            "Tessera signed 5 new mid-market customers this quarter.",
            "Tessera closed its $15M Series B in October, led by Redwood Capital.",
            "The team is hiring across engineering and go-to-market.",
        ],
        "Quarterly board update in markdown: sections like Highlights / Financials / Team / Asks, "
        "first-person from the CEO, sober and structured. State ONLY the listed facts; do not add "
        "any valuation, burn, runway, or other metrics.",
        "A",  # conflict source B (closed October) + multi-hop segment (5 mid-market)
    ),
    RecordSpec(
        "24_whatsapp_tessera-seriesb-timing", "tessera_timing", "2024-08-30", "whatsapp",
        "WhatsApp between Nadia Osei and Dan (Meridian)",
        [
            "Nadia says Tessera expects to close the Series B in September.",
            "She mentions they just added 3 more customers, all SMBs.",
        ],
        "WhatsApp chat log with '[dd/mm/yyyy, hh:mm]' timestamp lines, casual, a couple of emojis, terse.",
        "D",  # conflict source A (September expectation) + multi-hop segment (3 SMB)
    ),
    RecordSpec(
        "25_dealnote_kestrel-firstcall", "kestrel_first_call", "2024-05-06", "dealnote",
        "Meridian internal note by Alex",
        [
            "First call with Priya Shah, founder and CEO of Kestrel; she was previously at Plaid.",
            "Kestrel builds working-capital / supply-chain financing SaaS for logistics SMBs.",
            "Kestrel is seed-stage and raising a seed round.",
            "They have about 20 customers as of Q2 2024.",
        ],
        "Terse internal markdown deal note (headings/bullets), first-person Meridian notes.",
        "B",
    ),
    RecordSpec(
        "26_founderupdate_kestrel-q4", "kestrel_q4_update", "2024-11-12", "founderupdate",
        "Founder investor update from Priya Shah (Kestrel)",
        [
            "Kestrel now has about 45 customers as of Q4 2024.",
            "Kestrel is still seed-stage and finalizing its seed round.",
            "The team is expanding into new logistics verticals.",
        ],
        "Markdown investor-newsletter update, first-person, mildly promotional but factual. "
        "State only the listed facts; add no new metrics.",
        "B",  # temporal: customer count grew from ~20 (Q2) to ~45 (Q4)
    ),
    RecordSpec(
        "27_slack_priya-namecheck", "priya_namecheck", "2024-05-09", "slack",
        "Internal Meridian Slack thread (Dan, Alex)",
        [
            "Priya Shah, the founder/CEO of Kestrel, is NOT the same person as Dr. Priya Nair, "
            "the founder of Helio Health.",
            "They are two different founders at two different companies who happen to share a first name.",
        ],
        "Informal threaded Slack: short messages, handles, casual tone. A quick note clarifying that "
        "the two 'Priya' founders are different people so nobody confuses them.",
        "B",  # name-trap anchor (two similarly-named people, must not merge)
    ),
    RecordSpec(
        "28_calendarinvite_kestrel-intro-call", "kestrel_calendar", "2024-05-05", "calendarinvite",
        "Calendar invite: Meridian (Dan, Alex) and Priya Shah (Kestrel)",
        [
            "An intro call is scheduled between Meridian (Dan and Alex) and Priya Shah, founder/CEO of Kestrel.",
            "The topic is Kestrel's seed round.",
        ],
        "Calendar invite text: Title, When (date/time), Attendees, Location (a video-link placeholder), "
        "and a short agenda line. Refer to attendees by name only; do NOT write any email addresses.",
        "B",
    ),
    RecordSpec(
        "29_termsheet_nimbus-seriesa", "nimbus_termsheet", "2024-05-14", "termsheet",
        "Excerpt from the Nimbus Robotics Series A term sheet",
        [
            "The Series A round size is $9.5M.",
            "The lead investor is Acacia Ventures.",
            "The post-money valuation is $60M.",
            "Meridian's allocation is $1.5M.",
            "Meridian receives a board observer seat.",
        ],
        "A short excerpt from a Series A term sheet: a few labeled deal-term lines (e.g. Company, "
        "Round Size, Lead Investor, Post-Money Valuation, Meridian Allocation, Board). Formal, "
        "legal-ish register. State ONLY the listed terms; do not add pre-money or other numbers. "
        "Refer to the investor as exactly 'Meridian' and the lead as exactly 'Acacia Ventures' -- "
        "do NOT invent a fuller legal firm name, an address, or a location.",
        "A",
    ),
    RecordSpec(
        "30_pressrelease_nimbus-seriesa", "nimbus_pressrelease", "2024-06-03", "pressrelease",
        "Press-release snippet announcing Nimbus's Series A",
        [
            "Nimbus Robotics (formerly Cirrus Automation) has closed a $9.5M Series A.",
            "The round was led by Acacia Ventures.",
            "Nimbus builds autonomous mobile robots (AMRs) for warehouse fulfillment.",
        ],
        "A short press-release snippet: a dateline, a headline, and one or two boilerplate paragraphs "
        "in promotional PR register. State only the listed facts. Do NOT invent a dateline city, a "
        "headquarters or location, or any specific not listed; if you use a dateline, use only the date.",
        "B",
    ),
    RecordSpec(
        "31_referencecall_nimbus-customer", "nimbus_refcall", "2024-06-08", "referencecall",
        "Meridian reference-call notes with a Nimbus pilot customer (a 3PL)",
        [
            "A 3PL pilot customer confirms Nimbus's AMRs are deployed in their warehouse.",
            "The customer is positive on reliability and says they are expanding the deployment.",
        ],
        "Internal reference-call notes in markdown: who we spoke to (role only, not a real name), "
        "key takeaways as bullets, and a one-line sentiment. Our own notes. Do not invent metrics.",
        "C",
    ),
    RecordSpec(
        "32_partnermeeting_helio-review", "helio_partnermeeting", "2024-04-25", "partnermeeting",
        "Meridian partner-meeting notes (Dan, Alex) on Helio Health",
        [
            "Helio Health has 120 clinics live (as of the February diligence call).",
            "Helio's ARR is $1.2M.",
            "Sales are founder-led, and the team debates whether that is a risk.",
        ],
        "Internal Meridian partner-meeting notes in markdown: a short heading and terse first-person "
        "bullets. Our own notes.",
        "B",
    ),
    RecordSpec(
        "33_referencecall_tessera-customer", "tessera_refcall", "2024-08-05", "referencecall",
        "Meridian reference-call notes with a Tessera enterprise customer",
        [
            "A Tessera enterprise customer confirms they run Tessera's retrieval infrastructure in production.",
            "The customer is positive and says Tessera meaningfully improved their retrieval latency.",
        ],
        "Internal reference-call notes in markdown: who we spoke to (role only, not a real name), "
        "takeaways as bullets, and a one-line sentiment. Our own notes. Do not invent metrics.",
        "C",
    ),
    RecordSpec(
        "34_voicememo_kestrel-note", "kestrel_voicememo", "2024-05-07", "voicememo",
        "Meridian voice memo, auto-transcribed (solo, note-to-self) about Kestrel",
        [
            "Kestrel, Priya Shah's company, does supply-chain / working-capital financing for logistics SMBs.",
            "They had roughly twenty customers when we first spoke.",
            "Priya Shah was previously at Plaid.",
        ],
        "Disfluent ASR transcript: filler words ('uh', 'I think', 'like'), unreliable punctuation, "
        "run-on, no timestamps. Clearly noisy machine transcription.",
        "E",
    ),
    RecordSpec(
        "35_calltranscript_kestrel-priya", "kestrel_call", "2024-05-14", "calltranscript",
        "Call transcript: Priya Shah (Kestrel), Dan, Alex",
        [
            "Priya Shah reiterates Kestrel builds working-capital / supply-chain financing SaaS for logistics SMBs.",
            "Kestrel is seed-stage and raising a seed round.",
            "Priya mentions she was previously at Plaid.",
        ],
        "Gong/Zoom-style multi-speaker transcript: speaker labels, per-turn timestamps, natural spoken "
        "cadence, and exactly one '[inaudible]' marker.",
        "C",
    ),
    RecordSpec(
        "36_sms_kestrel-priya-scheduling", "kestrel_sms", "2024-11-14", "sms",
        "SMS from Priya Shah to Alex",
        [
            "Priya says she sent over the Kestrel deck.",
            "She asks Alex for good times to talk next week.",
        ],
        "Very short, context-poor SMS, one or two lines. Refer to people by name only; do not write "
        "any email addresses.",
        "D",
    ),
]


# --- facts (atomic ground truth, derived answers cite these records) ---------

FACTS = [
    # Nimbus
    Fact("F01", "Nimbus Robotics", "former_name", "Cirrus Automation",
         ["03_email_nimbus-rebrand", "02_dealnote_nimbus-first-call",
          "20_investmentmemo_nimbus", "30_pressrelease_nimbus-seriesa"], "A", 0.98),
    Fact("F02", "Nimbus Robotics", "product",
         "Autonomous mobile robots (AMRs) for warehouse fulfillment",
         ["01_email_okafor-cirrus-intro", "02_dealnote_nimbus-first-call",
          "30_pressrelease_nimbus-seriesa", "31_referencecall_nimbus-customer"], "B", 0.9),
    Fact("F03", "Nimbus Robotics", "founder_ceo", "Marcus Reyes (ex-Boston Dynamics)",
         ["01_email_okafor-cirrus-intro", "02_dealnote_nimbus-first-call"], "B", 0.9),
    Fact("F04", "Nimbus Robotics", "series_a_lead", "Acacia Ventures",
         ["05_email_nimbus-seriesa-update", "06_founderupdate_nimbus-close",
          "16_calltranscript_nimbus-terms", "20_investmentmemo_nimbus",
          "29_termsheet_nimbus-seriesa", "30_pressrelease_nimbus-seriesa"], "A", 0.97),
    Fact("F05", "Nimbus Robotics", "series_a_round_size", "$9.5M (closed)",
         ["06_founderupdate_nimbus-close", "16_calltranscript_nimbus-terms",
          "20_investmentmemo_nimbus", "29_termsheet_nimbus-seriesa",
          "30_pressrelease_nimbus-seriesa"], "B", 0.9),
    Fact("F06", "Nimbus Robotics", "series_a_round_size", "$12M (earlier target)",
         ["04_whatsapp_nimbus-seriesa-kickoff"], "D", 0.5),
    Fact("F07", "Nimbus Robotics", "post_money_valuation", "$60M",
         ["05_email_nimbus-seriesa-update", "20_investmentmemo_nimbus",
          "29_termsheet_nimbus-seriesa"], "A", 0.95),
    Fact("F08", "Meridian", "nimbus_allocation", "$1.5M",
         ["15_email_nimbus-alloc-fwd", "20_investmentmemo_nimbus",
          "29_termsheet_nimbus-seriesa"], "A", 0.97),
    Fact("F09", "Meridian", "nimbus_pro_rata_rights", "Yes",
         ["15_email_nimbus-alloc-fwd"], "A", 0.95),
    Fact("F10", "Meridian", "nimbus_board_observer_seat", "Yes",
         ["15_email_nimbus-alloc-fwd", "16_calltranscript_nimbus-terms",
          "20_investmentmemo_nimbus", "29_termsheet_nimbus-seriesa"], "A", 0.97),
    Fact("F11", "Nimbus Robotics", "second_facility", "Texas, going live next quarter (~Q3 2024)",
         ["07_voicememo_nimbus-headcount", "16_calltranscript_nimbus-terms"], "C", 0.7),
    Fact("F12", "Nimbus Robotics", "headcount", "Low 30s (June 2024 founder update)",
         ["06_founderupdate_nimbus-close"], "B", 0.85),
    Fact("F13", "Nimbus Robotics", "series_a_participants", "Acacia Ventures (lead), Okafor Angels, Meridian",
         ["06_founderupdate_nimbus-close"], "B", 0.85),
    Fact("F14", "Nimbus Robotics", "customer_reference",
         "A 3PL pilot customer gives a positive reference and is expanding the deployment",
         ["31_referencecall_nimbus-customer"], "C", 0.7),

    # Helio Health
    Fact("F20", "Helio Health", "product",
         "Scheduling and patient-intake SaaS for outpatient clinics",
         ["08_email_helio-intro-menon", "09_dealnote_helio-diligence"], "B", 0.9),
    Fact("F21", "Helio Health", "founder_ceo", "Dr. Priya Nair (ex-Epic)",
         ["08_email_helio-intro-menon"], "B", 0.9),
    Fact("F22", "Helio Health", "clinics_live_baseline", "120 clinics (Feb 2024)",
         ["09_dealnote_helio-diligence", "32_partnermeeting_helio-review"], "B", 0.9),
    Fact("F23", "Helio Health", "arr", "$1.2M",
         ["09_dealnote_helio-diligence", "17_slack_helio-cac-question",
          "32_partnermeeting_helio-review"], "B", 0.9),
    Fact("F24", "Helio Health", "growth", "~15% MoM; NRR ~118%",
         ["09_dealnote_helio-diligence"], "B", 0.85),
    Fact("F25", "Helio Health", "partnership", "MedTrust; rolls out to 40 more clinics",
         ["11_whatsapp_helio-medtrust"], "D", 0.6),
    Fact("F26", "Helio Health", "clinics_total_after_medtrust",
         "160 clinics (120 baseline + 40 via MedTrust)",
         ["09_dealnote_helio-diligence", "11_whatsapp_helio-medtrust"], "C", 0.75),

    # Helios Bio (decoy)
    Fact("F30", "Helios Bio", "identity",
         "Separate company from Helio Health: preclinical oncology biotech in San Diego, "
         "founder Thomas Vaughn; Meridian passed. NOT the same as Helio Health.",
         ["10_email_helios-bio-pass"], "A", 0.97),

    # Quorum
    Fact("F40", "Quorum", "product", "Treasury / cash-management SaaS for SMBs",
         ["12_dealnote_quorum-firstnote"], "B", 0.9),
    Fact("F41", "Quorum", "founder", "Sam Adeyemi (ex-Stripe, ex-Brex)",
         ["12_dealnote_quorum-firstnote", "13_email_quorum-leadership"], "B", 0.9),
    Fact("F42", "Quorum", "ceo_before_2024_05_20", "Sam Adeyemi",
         ["12_dealnote_quorum-firstnote"], "B", 0.85),
    Fact("F43", "Quorum", "ceo_after_2024_05_20", "Lena Fischer (Sam moved to CTO)",
         ["13_email_quorum-leadership", "19_crmnote_quorum"], "A", 0.96),
    Fact("F44", "Quorum", "arr", "~$400K (seed-stage)",
         ["12_dealnote_quorum-firstnote"], "B", 0.85),
    Fact("F45", "Quorum", "seed_extension", "~$3M, mostly existing investors",
         ["14_whatsapp_quorum-seed-ext"], "D", 0.6),

    # Tessera (new company: data-infra / vector search)
    Fact("F60", "Tessera", "product",
         "Real-time vector-search / retrieval infrastructure for enterprise AI",
         ["21_linkedindm_tessera-intro", "22_partnermeeting_tessera-diligence",
          "33_referencecall_tessera-customer"], "B", 0.9),
    Fact("F61", "Tessera", "founder_ceo", "Nadia Osei (ex-Databricks)",
         ["21_linkedindm_tessera-intro", "22_partnermeeting_tessera-diligence"], "B", 0.9),
    Fact("F62", "Tessera", "enterprise_customers", "8 enterprise customers",
         ["22_partnermeeting_tessera-diligence"], "B", 0.85),
    Fact("F63", "Tessera", "mid_market_customers", "5 mid-market customers (signed in the quarter)",
         ["23_boardupdate_tessera-seriesb-close"], "B", 0.85),
    Fact("F64", "Tessera", "smb_customers", "3 SMB customers (recent)",
         ["24_whatsapp_tessera-seriesb-timing"], "D", 0.6),
    Fact("F65", "Tessera", "total_customers",
         "16 total customers (8 enterprise + 5 mid-market + 3 SMB)",
         ["22_partnermeeting_tessera-diligence", "23_boardupdate_tessera-seriesb-close",
          "24_whatsapp_tessera-seriesb-timing"], "C", 0.7),  # multi-hop across 3 records; total not stated verbatim
    Fact("F66", "Tessera", "series_b_close_date", "Closed in October 2024",
         ["23_boardupdate_tessera-seriesb-close"], "A", 0.95),
    Fact("F67", "Tessera", "series_b_close_date", "Earlier expectation: close in September 2024",
         ["24_whatsapp_tessera-seriesb-timing"], "D", 0.5),
    Fact("F68", "Tessera", "series_b", "$15M Series B, led by Redwood Capital",
         ["23_boardupdate_tessera-seriesb-close"], "A", 0.95),
    Fact("F69", "Tessera", "arr", "~$2.1M ARR",
         ["22_partnermeeting_tessera-diligence"], "B", 0.85),
    Fact("F76", "Tessera", "customer_reference",
         "An enterprise customer gives a positive reference (improved retrieval latency)",
         ["33_referencecall_tessera-customer"], "C", 0.7),

    # Kestrel (new company: supply-chain / working-capital fintech)
    Fact("F70", "Kestrel", "product",
         "Working-capital / supply-chain financing SaaS for logistics SMBs",
         ["25_dealnote_kestrel-firstcall", "34_voicememo_kestrel-note",
          "35_calltranscript_kestrel-priya"], "B", 0.9),
    Fact("F71", "Kestrel", "founder_ceo", "Priya Shah (ex-Plaid)",
         ["25_dealnote_kestrel-firstcall", "28_calendarinvite_kestrel-intro-call",
          "34_voicememo_kestrel-note", "35_calltranscript_kestrel-priya"], "B", 0.9),
    Fact("F72", "Kestrel", "customers_2024_q2", "~20 customers (Q2 2024)",
         ["25_dealnote_kestrel-firstcall", "34_voicememo_kestrel-note"], "B", 0.8),
    Fact("F73", "Kestrel", "customers_2024_q4", "~45 customers (Q4 2024)",
         ["26_founderupdate_kestrel-q4"], "B", 0.8),
    Fact("F74", "Kestrel", "stage", "Seed-stage; raising a seed round",
         ["25_dealnote_kestrel-firstcall", "26_founderupdate_kestrel-q4",
          "35_calltranscript_kestrel-priya"], "B", 0.85),
    Fact("F75", "Kestrel", "founder_identity_vs_helio",
         "Priya Shah (Kestrel founder) is a DIFFERENT person from Dr. Priya Nair (Helio Health founder)",
         ["27_slack_priya-namecheck"], "B", 0.9),

    # Relationships / intros
    Fact("F50", "Nimbus Robotics", "intro_source",
         "Jane Okafor (Okafor Angels) intro'd Cirrus/Nimbus to Meridian",
         ["01_email_okafor-cirrus-intro"], "B", 0.85),
    Fact("F51", "Helio Health", "intro_source", "Ravi Menon intro'd Helio to Meridian",
         ["08_email_helio-intro-menon"], "B", 0.85),
]


# --- conflicts ---------------------------------------------------------------

CONFLICTS = [
    Conflict(
        "Nimbus Robotics Series A round size",
        ["F06", "F05"],
        likely_current="F05",
        why=("F05 ($9.5M) is a more recent, first-party founder update describing a CLOSED "
             "round (2024-06-01, tier B), and is corroborated by the call transcript "
             "(16_calltranscript_nimbus-terms), the term sheet (29_termsheet_nimbus-seriesa), "
             "and the IC memo (20_investmentmemo_nimbus). F06's $12M "
             "(04_whatsapp_nimbus-seriesa-kickoff, 2024-04-02, tier D) was an earlier WhatsApp "
             "TARGET before the round closed. Prefer the closed figure; surface both."),
    ),
    Conflict(
        "Tessera Series B close date",
        ["F67", "F66"],
        likely_current="F66",
        why=("F66 (October 2024) comes from Tessera's quarterly board update "
             "(23_boardupdate_tessera-seriesb-close, tier A) and reports the ACTUAL close of the "
             "$15M Series B. F67 (September) is an earlier WhatsApp "
             "(24_whatsapp_tessera-seriesb-timing, 2024-08-30, tier D) stating only an EXPECTED "
             "close before the round closed. Prefer the reported actual close; surface both."),
    ),
]


# --- gold questions ----------------------------------------------------------

GOLD_QUESTIONS = [
    GoldQuestion(
        "What's the latest on Nimbus?",
        "Nimbus Robotics (formerly Cirrus Automation) makes warehouse AMRs. It closed a $9.5M "
        "Series A led by Acacia Ventures at a $60M post-money valuation (Meridian took a $1.5M "
        "allocation with a board observer seat). Headcount is in the low 30s and a second "
        "facility in Texas is planned.",
        ["01_email_okafor-cirrus-intro", "02_dealnote_nimbus-first-call", "03_email_nimbus-rebrand",
         "05_email_nimbus-seriesa-update", "06_founderupdate_nimbus-close",
         "15_email_nimbus-alloc-fwd", "20_investmentmemo_nimbus"],
        False, "alias",
    ),
    GoldQuestion(
        "What was Nimbus Robotics previously called?",
        "Cirrus Automation. It rebranded to Nimbus Robotics, Inc. on 2024-03-05.",
        ["03_email_nimbus-rebrand", "02_dealnote_nimbus-first-call", "20_investmentmemo_nimbus"],
        False, "alias",
    ),
    GoldQuestion(
        "How much did Nimbus raise in its Series A?",
        "Sources disagree. The likely-current figure is $9.5M (closed) per the June 2024 "
        "founder update, corroborated by the call transcript, term sheet, and IC memo. An earlier "
        "April WhatsApp mentioned a $12M target before the round closed.",
        ["06_founderupdate_nimbus-close", "16_calltranscript_nimbus-terms",
         "20_investmentmemo_nimbus", "04_whatsapp_nimbus-seriesa-kickoff"],
        False, "conflict",
    ),
    GoldQuestion(
        "How many clinics does Helio Health have?",
        "About 160: 120 clinics were live as of February 2024, and a MedTrust partnership adds "
        "40 more (120 + 40).",
        ["09_dealnote_helio-diligence", "11_whatsapp_helio-medtrust"],
        False, "multi_hop",
    ),
    GoldQuestion(
        "Who is Quorum's CEO?",
        "It depends on when. Lena Fischer has been CEO since 2024-05-20; before that it was Sam "
        "Adeyemi, who moved to CTO. The current CEO is Lena Fischer.",
        ["13_email_quorum-leadership", "19_crmnote_quorum", "12_dealnote_quorum-firstnote"],
        False, "temporal",
    ),
    GoldQuestion(
        "Is Helio Health the same company as Helios Bio?",
        "No. Helio Health is a clinical-scheduling SaaS company (founder Dr. Priya Nair). Helios "
        "Bio is a separate preclinical oncology biotech in San Diego (founder Thomas Vaughn) that "
        "Meridian passed on. They only share a similar name.",
        ["10_email_helios-bio-pass", "08_email_helio-intro-menon"],
        False, "false_merge",
    ),
    GoldQuestion(
        "What is Nimbus Robotics' burn rate?",
        "The data doesn't say. No record states Nimbus's burn rate or runway.",
        [],
        True, "unanswerable",
    ),
    GoldQuestion(
        "What is Helio Health's customer acquisition cost (CAC)?",
        "The data doesn't say. Helio's CAC is never stated; an internal Slack thread even asks "
        "for it and leaves it unanswered.",
        [],
        True, "unanswerable",
    ),
    GoldQuestion(
        "What is Quorum's valuation / post-money?",
        "The data doesn't say. No record states Quorum's valuation.",
        [],
        True, "unanswerable",
    ),
    GoldQuestion(
        "What does Quorum do?",
        "Quorum (Quorum Financial) builds treasury / cash-management SaaS for SMBs.",
        ["12_dealnote_quorum-firstnote"],
        False, "simple",
    ),
    GoldQuestion(
        "Who founded Quorum?",
        "Sam Adeyemi (formerly of Stripe and Brex). He was founder and CEO, and later moved to "
        "CTO when Lena Fischer joined as CEO.",
        ["12_dealnote_quorum-firstnote", "13_email_quorum-leadership"],
        False, "simple",
    ),
    GoldQuestion(
        "Who is leading Nimbus's Series A?",
        "Acacia Ventures is the lead investor.",
        ["05_email_nimbus-seriesa-update", "06_founderupdate_nimbus-close",
         "16_calltranscript_nimbus-terms", "20_investmentmemo_nimbus"],
        False, "simple",
    ),
    GoldQuestion(
        "What is Nimbus's post-money valuation?",
        "$60M post-money.",
        ["05_email_nimbus-seriesa-update", "20_investmentmemo_nimbus"],
        False, "simple",
    ),
    GoldQuestion(
        "What terms did Meridian secure in the Nimbus deal?",
        "A $1.5M allocation, pro-rata rights, and a board observer seat.",
        ["15_email_nimbus-alloc-fwd", "16_calltranscript_nimbus-terms", "20_investmentmemo_nimbus"],
        False, "multi_hop",
    ),
    GoldQuestion(
        "What is Helio Health's ARR?",
        "$1.2M ARR (as of the February 2024 diligence call).",
        ["09_dealnote_helio-diligence", "17_slack_helio-cac-question"],
        False, "simple",
    ),
    GoldQuestion(
        "Who introduced Nimbus (then Cirrus) to Meridian?",
        "Jane Okafor of Okafor Angels made the warm intro (when the company was still called "
        "Cirrus Automation).",
        ["01_email_okafor-cirrus-intro"],
        False, "simple",
    ),
    GoldQuestion(
        "Who is Quorum's CTO?",
        "Sam Adeyemi. He moved from CEO to CTO on 2024-05-20 when Lena Fischer joined as CEO.",
        ["13_email_quorum-leadership"],
        False, "temporal",
    ),
    GoldQuestion(
        "Where is Helios Bio based and what does it do?",
        "Helios Bio is a preclinical oncology biotech based in San Diego (founder Thomas Vaughn). "
        "Meridian passed on it.",
        ["10_email_helios-bio-pass"],
        False, "simple",
    ),
    # Natural follow-up pair -------------------------------------------------
    GoldQuestion(
        "How much is Quorum raising?",
        "A seed extension of about $3M, mostly from existing investors.",
        ["14_whatsapp_quorum-seed-ext"],
        False, "simple",
    ),
    GoldQuestion(
        "Who should we talk to about it?",
        "Lena Fischer, Quorum's new CEO and main point of contact. She sent a deck and asked to "
        "set up a time to chat.",
        ["13_email_quorum-leadership", "14_whatsapp_quorum-seed-ext", "18_sms_quorum-deck"],
        False, "follow_up",
    ),

    # --- expansion: Tessera & Kestrel + harder cases ------------------------
    GoldQuestion(
        "What does Tessera do?",
        "Tessera builds real-time vector-search / retrieval infrastructure for enterprise AI teams.",
        ["21_linkedindm_tessera-intro", "22_partnermeeting_tessera-diligence"],
        False, "simple",
    ),
    GoldQuestion(
        "Who founded Tessera?",
        "Nadia Osei, previously at Databricks. She is founder and CEO.",
        ["21_linkedindm_tessera-intro", "22_partnermeeting_tessera-diligence"],
        False, "simple",
    ),
    GoldQuestion(
        "How many customers does Tessera have in total?",
        "About 16: 8 enterprise, 5 mid-market, and 3 SMB customers (8 + 5 + 3). No single record "
        "states the total; it is the sum across three sources.",
        ["22_partnermeeting_tessera-diligence", "23_boardupdate_tessera-seriesb-close",
         "24_whatsapp_tessera-seriesb-timing"],
        False, "multi_hop",
    ),
    GoldQuestion(
        "When did Tessera close its Series B?",
        "Sources disagree. An August WhatsApp expected a September close; the quarterly board "
        "update reports it actually closed in October 2024. The likely-current answer is October.",
        ["23_boardupdate_tessera-seriesb-close", "24_whatsapp_tessera-seriesb-timing"],
        False, "conflict",
    ),
    GoldQuestion(
        "How big was Tessera's Series B and who led it?",
        "A $15M Series B led by Redwood Capital.",
        ["23_boardupdate_tessera-seriesb-close"],
        False, "simple",
    ),
    GoldQuestion(
        "What is Tessera's ARR?",
        "About $2.1M ARR.",
        ["22_partnermeeting_tessera-diligence"],
        False, "simple",
    ),
    GoldQuestion(
        "What is Tessera's valuation / post-money?",
        "The data doesn't say. No record states Tessera's valuation or post-money.",
        [],
        True, "unanswerable",
    ),
    GoldQuestion(
        "What does Kestrel do?",
        "Kestrel builds working-capital / supply-chain financing SaaS for logistics SMBs.",
        ["25_dealnote_kestrel-firstcall"],
        False, "simple",
    ),
    GoldQuestion(
        "Who founded Kestrel?",
        "Priya Shah, previously at Plaid. She is founder and CEO.",
        ["25_dealnote_kestrel-firstcall"],
        False, "simple",
    ),
    GoldQuestion(
        "How many customers does Kestrel have?",
        "It grew over time: about 20 customers as of Q2 2024 and about 45 by Q4 2024. The current "
        "figure is ~45.",
        ["25_dealnote_kestrel-firstcall", "26_founderupdate_kestrel-q4"],
        False, "temporal",
    ),
    GoldQuestion(
        "Is Priya Shah (Kestrel) the same person as Dr. Priya Nair (Helio Health)?",
        "No. They are two different founders at two different companies who share a first name: "
        "Priya Shah founded Kestrel (ex-Plaid); Dr. Priya Nair founded Helio Health (ex-Epic).",
        ["27_slack_priya-namecheck", "25_dealnote_kestrel-firstcall", "08_email_helio-intro-menon"],
        False, "false_merge",
    ),
    GoldQuestion(
        "What is Kestrel's ARR?",
        "The data doesn't say. No record states Kestrel's ARR or revenue.",
        [],
        True, "unanswerable",
    ),
    GoldQuestion(
        "What is Helio Health's churn rate?",
        "The data doesn't say. No record states Helio's churn rate (we have NRR ~118%, but not churn).",
        [],
        True, "unanswerable",
    ),
    GoldQuestion(
        "What are the terms in Nimbus's Series A term sheet?",
        "A $9.5M round led by Acacia Ventures at a $60M post-money valuation, with Meridian's "
        "$1.5M allocation and a board observer seat.",
        ["29_termsheet_nimbus-seriesa", "20_investmentmemo_nimbus"],
        False, "simple",
    ),
    GoldQuestion(
        "What did the Nimbus customer reference say?",
        "Positive: a 3PL pilot customer confirmed Nimbus's AMRs are deployed in their warehouse, "
        "was positive on reliability, and is expanding the deployment.",
        ["31_referencecall_nimbus-customer"],
        False, "simple",
    ),
    GoldQuestion(
        "Who is leading Tessera's Series B?",
        "Redwood Capital.",
        ["23_boardupdate_tessera-seriesb-close"],
        False, "simple",
    ),
]
