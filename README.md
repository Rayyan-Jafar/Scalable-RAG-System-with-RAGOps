# Scalable RAG System with RAGOps: Insurance Policy QA

A production-style Retrieval-Augmented Generation system that answers questions about
**UBL Insurers policy wordings and claim procedures**. Every answer cites the policy pages it
came from, or the system declines when the documents don't contain the answer. The system is
split into independently scalable services, runs on a sharded and replicated Qdrant cluster,
is fully observable (metrics, structured logs, alerts, dashboards), and is evaluated with a
hand-verified question set, retrieval experiments, load tests and fault-injection tests.

```mermaid
flowchart LR
    U[client] --> GW[Nginx gateway<br/>rate limit · LB]
    GW --> QA[query-api ×N<br/>orchestration · abstention gate · admission control]
    QA --> EMB[embedding ×N<br/>bge-small · BM25 · reranker]
    QA --> RET[retrieval ×N]
    QA --> GEN[generation ×N<br/>LLM client · circuit breaker]
    RET --> QD[(Qdrant cluster<br/>3 nodes · 3 shards × RF 2)]
    GEN --> LLM[LLM API<br/>Groq / mock]
    GW --> IA[ingestion-api]
    IA --> RQ[(Redis queue)]
    RQ --> W[ingestion-worker ×N<br/>parse · OCR · chunk]
    W --> EMB
    W --> QD
    subgraph observability
      P[Prometheus] --- G[Grafana] --- L[Loki]
      A[Alertmanager]
    end
```

## Contents

| | |
|---|---|
| [Quick start](#quick-start) | install and deploy with one command |
| [Using the API](#using-the-api) | ask questions, upload documents |
| [Dataset](#dataset) | corpus and evaluation questions |
| [Results](#results) | where the measurements are |
| [Documentation](#documentation) | engineering explainers for every part of the system |
| [Repository layout](#repository-layout) | |

## Quick start

**Prerequisites:** Docker Engine 24+ with Compose v2, about 6 GB free RAM, and internet access
for the first build. Models are baked into the images.

```bash
git clone <this repository> && cd Scalable-RAG-System-with-RAGOps
cp .env.example .env
#   either: set LLM_API_KEY=<your Groq key>        (real answers)
#   or:     uncomment the "mock LLM" block in .env  (no key; simulated answers, for load tests)
docker compose up --build -d
docker compose ps        # wait until services are "healthy"
```

On start the ingestion API enqueues every PDF in `data/raw` and `data/supplementary`, and the
workers parse, OCR (3 of the policy PDFs are scanned images), chunk, embed and index them. On
a laptop this takes a few minutes, mostly OCR. Follow progress with:

```bash
curl -s localhost:8080/ingest/stats            # chunks per document
```

| URL | What |
|---|---|
| <http://localhost:8080> | public API (gateway); OpenAPI docs at `/docs` |
| <http://localhost:3000> | Grafana dashboards (anonymous read-only; admin password in `.env`) |
| <http://localhost:9090> | Prometheus (localhost only) |

**Scale any service on its own:**

```bash
docker compose up -d --scale embedding=4 --scale query-api=4 --scale ingestion-worker=3
```

**Live Grafana URL** (public, no cloud account needed):

```bash
docker compose --profile tunnel up -d tunnel
docker compose logs tunnel | grep -o 'https://[a-z0-9-]*\.trycloudflare\.com'
```

The quick-tunnel URL changes on every start, so the current one has to be read from the logs
after deployment. See [05-observability.md §5.6](docs/05-observability.md#56-live-url).

**Bonus features.** Hybrid search is **on by default** because it measured better (see
[06-evaluation.md](docs/06-evaluation.md)). Off by default: Redis query cache, reranking,
RabbitMQ queue, Kubernetes + HPA, OpenTelemetry tracing, CI evaluation gate, document
versioning. See [09-bonus-features.md](docs/09-bonus-features.md).

## Using the API

```bash
curl -s localhost:8080/v1/query -H 'Content-Type: application/json' \
  -d '{"question": "Is flood damage covered under the motor policy?"}'
```

The response contains the `answer` with `[n]` citation markers, `citations` (document, page,
section, snippet), `abstained` + `abstain_reason`, token `usage` and cost, per-stage
`timings_ms`, and a `request_id` that finds the request in the logs. Optional fields:
`top_k`, `mode` (`dense`/`hybrid`), `rerank`.

```bash
curl -s -F file=@my-policy.pdf localhost:8080/ingest/upload      # index a new document
curl -s localhost:8080/ingest/jobs                                # job status
```

Full reference, including error codes and the degraded response when the LLM is down:
[docs/api.md](docs/api.md).

## Dataset

* **Corpus:** 9 PDFs (71 pages). 5 UBL Insurers policy wordings (domestic air travel, home,
  motor, personal accident, international travel) from the instructor snapshot, plus 4 claim
  procedure documents (health, motor, non-motor, travel), which are in the brief's scope.
  Source URLs, page counts and SHA-256 hashes are in [`data/manifest.json`](data/manifest.json).
  Details and data-quality findings: [docs/dataset.md](docs/dataset.md).
* **Evaluation set:** **66 hand-verified questions** in
  [`evaluation/dataset/eval_questions.jsonl`](evaluation/dataset/eval_questions.jsonl):

  | simple | complex | cross-document | exclusions | unanswerable | irrelevant |
  |---|---|---|---|---|---|
  | 22 | 14 | 12 | 7 | 6 | 5 |

  Each question has a reference answer and reference sources (document + pages). All 10
  sample questions from the brief are included. **Readable list with reference answers:
  [docs/eval-questions.md](docs/eval-questions.md).**

  Questions marked ★ are the brief's sample queries. Reference answers were written from the
  documents and **need human review** before the results are used in a report (see
  [dataset.md](docs/dataset.md)).

<!-- QUESTIONS:START -->
<details>
<summary><b>All 66 questions with reference answers</b> (click to expand)</summary>

| category | questions | required |
|---|---|---|
| simple | 22 | ≥ 15 |
| complex | 14 | ≥ 10 |
| cross_document | 12 | ≥ 10 |
| exclusions | 7 | ≥ 5 |
| unanswerable | 6 | ≥ 5 |
| irrelevant | 5 | ≥ 5 |
| **total** | **66** | ≥ 50 |

## Simple

| id | question | reference answer | sources |
|---|---|---|---|
| s01 | What is the maximum duration of a single covered trip under the domestic air travel policy? | A covered trip under the domestic air travel policy must not exceed 7 days; the period of cover is up to a maximum of 7 consecutive days within Pakistan. | `domestic-air-travel-policy-wording` p.1,2 |
| s02 | What is the maximum insured age under the international travel insurance policy? | The maximum insured age under the international travel policy is 85 years (COVID-19 cover is limited to insured persons up to 65 years of age). | `policy-wording-scheduleex-countries` p.1 |
| s03 | If I lose my credit card abroad, how much will the international travel policy advance and how soon must I repay it? | If the insured is deprived of cash due to loss of a credit card abroad, the company will advance funds up to USD 1,000. The sum must be repaid within 45 days, and the assistance company requires a valid counter guarantee or deposit before advancing funds. | `policy-wording-scheduleex-countries` p.3 |
| s04 | What is the compensation limit for loss of a CNIC or driving licence under the domestic air travel policy? | The domestic air travel policy pays for the loss of a CNIC and/or driving licence that is forcibly snatched while on a trip during the policy period, up to PKR 1,000. | `domestic-air-travel-policy-wording` p.9 |
| s05 | What is the maximum amount payable for loss of a passport under the international travel policy? | If the insured's passport is lost while abroad, the company pays the expenses of obtaining a new passport or equivalent consular document up to a maximum of USD 300. | `policy-wording-scheduleex-countries` p.6 |
| s06 | After how long a delay does the domestic air travel policy pay for flight cancellation or delayed departure? | The domestic policy pays reasonable additional expenses if the trip is cancelled and/or delayed by the common carrier for 2 hours from the scheduled time until travel becomes possible. Expenses must be supported by receipts and are limited to the sum covered in the policy schedule. | `domestic-air-travel-policy-wording` p.7 |
| s07 | What does emergency dental care cover under the international travel policy? | Emergency dental care provides dental assistance abroad, subject to the limit and per-claim deductible in the selected schedule, and is restricted to treatment of pain, infection and removal of the affected tooth. | `policy-wording-scheduleex-countries` p.3 |
| s08 | How long must checked-in baggage be missing before it is treated as permanently lost under the international travel policy? | The period is the one stipulated by the carrier company, with a minimum of 21 days. | `policy-wording-scheduleex-countries` p.3 |
| s09 | Does the international travel policy pay to send dependent children home if they are left unattended, and up to what age? | Yes. If dependent children aged less than 17 are left unattended because of an insured accident or illness, the assistance company arranges and pays one-way economy air or 1st class rail transport to their place of residence, with a qualified attendant provided free if required. | `policy-wording-scheduleex-countries` p.7 |
| s10 | How long does a travel insurance reimbursement claim usually take to be processed? | Reimbursement travel claims usually take about 25 working days to process, although they can be paid earlier depending on how fast documents are provided. Direct-settlement claims take approximately 7 days from submission of the final document, provided all documents are in order. | `travel-claims-procedure` p.1 |
| s11 | What is the geographical coverage of the domestic air travel policy? | The domestic air travel policy covers Pakistan except the insured's city of residence. | `domestic-air-travel-policy-wording` p.2 |
| s12 ★ | Does international travel insurance cover medical emergencies? | Yes. If the insured falls ill or is injured outside the usual country of residence, the company meets the usual, customary, necessary and reasonable costs of hospitalisation, surgery, medical fees and prescribed pharmaceutical products, up to the limit of the selected schedule. Related benefits include emergency medical evacuation, transport or repatriation, and emergency dental care. | `policy-wording-scheduleex-countries` p.2,7,12 |
| s13 | Which documents does the travel claim procedure ask for when intimating a travel claim? | The travel claim procedure lists a passport copy, visa copy, CNIC and policy copy, along with claim details such as the policy number, contact details of the person intimating the claim, date, time, place and nature of the loss, and hospital details if the insured is hospitalised. Other documents vary case to case because each travel policy covers more than 20 perils. | `travel-claims-procedure` p.1 |
| s14 ★ | What risks are covered under the motor insurance policy? | Section I covers loss of or damage to the car and its accessories caused by accidental external means; fire, external explosion, self-ignition, lightning or frost; burglary, housebreaking or theft; malicious acts; riot and strike; flood, hail, wind, hurricane, cyclone, tornado or typhoon; earthquake, volcanic eruption or other convulsion of nature; and damage in transit by air, road, rail, inland waterway, lift or elevator. Section II covers legal liability to third parties for death or bodily injury and for damage to their property. Section III pays reasonable medical expenses up to Rs. 700 per accident for the insured or occupants of the car. | `motor-insurance-policy-wording` p.1 |
| s15 | What is the maximum medical expense the motor policy pays per accident? | Section III pays reasonable medical expenses not exceeding Rs. 700 per accident for bodily injury to the insured or any occupant of the car caused directly by an accident to the car. | `motor-insurance-policy-wording` p.1 |
| s16 | What depreciation rate is applied to replacement parts for a car that is 30 months old? | 30%: the depreciation clause applies 30% for vehicles aged 25-36 months. Depreciation applies to all replacements, including glass and plastic items, and is counted from the year of manufacture, not the year of registration. | `motor-insurance-policy-wording` p.3 |
| s17 | How much will the motor policy pay to protect and remove a disabled car to the nearest repairer? | If the car is disabled by covered loss or damage, the company bears the reasonable cost of protection, removal to the nearest repairers and redelivery, up to Rs. 500 in total for any one accident. | `motor-insurance-policy-wording` p.1 |
| s18 | Can a motor insurance policy be transferred to a new owner of the car? | No, not without the company's written consent. If the vehicle is disposed of, the certificate of insurance must be returned at once; failing to do so is an offence under the Motor Vehicles Act, 1939. | `motor-insurance-policy-wording` p.3 |
| s19 | What deductible applies to earthquake losses under the home insurance policy? | Each and every loss caused by earthquake (other than loss or damage by fire caused by earthquake) is subject to a deductible of Rs. 15,000. The excess clause does not apply to goods or materials stored in the open. | `home-insurance-policy-wording` p.13 |
| s20 | What deductible applies to storm, flood or other atmospheric disturbance losses under the home insurance policy? | Each and every loss from the perils in the atmospheric disturbance clause (hail, snow, wind, hurricane, cyclone, tornado, typhoon, rain and flood) is subject to a deductible of Rs. 25,000. | `home-insurance-policy-wording` p.14 |
| s21 | Within what period must death or permanent disablement occur after an accident to be covered by the personal accident policy? | Death or permanent disablement must occur within twelve calendar months of the injury. Disablement counts as permanent if it lasts twelve calendar months and is then beyond hope of improvement. | `personal-accident-insurance-policy-wording` p.1 |
| s22 | How soon must an accident be reported under the personal accident policy? | Written notice must be given to the company within fourteen days of the accident. A medical report from an approved, qualified practitioner must be sent within seven days of the company's demand. For loss of sight or amputation occurring more than fourteen days after the accident, notice must be given within one calendar month of that loss. | `personal-accident-insurance-policy-wording` p.2 |

## Complex

| id | question | reference answer | sources |
|---|---|---|---|
| c01 | Under the international travel policy, what costs are covered for a family member if the insured is hospitalised abroad for more than seven days while travelling alone? | If the insured is hospitalised for more than seven days and was travelling alone, the policy pays for one immediate family member (or a person appointed by the insured with the same country of residence): an economy air ticket or 1st class rail ticket to the place of hospitalisation, and accommodation there up to USD 100 per day for a maximum of 10 days. | `policy-wording-scheduleex-countries` p.5 |
| c02 | What does the international travel policy pay for a delayed departure, and what must the insured provide to make a claim? | If booked transport is delayed by at least 8 hours due to strike or industrial action, adverse weather, mechanical breakdown or a structural defect of the carrier, the policy pays additional transport, hotel accommodation and maintenance expenses on the outward journey, up to USD 500 on presentation of original invoices. The insured must obtain written confirmation from the carrier or its agents of the actual departure date and time and the reason for the delay; the claim is calculated from the actual departure time. | `policy-wording-scheduleex-countries` p.4 |
| c03 | When will the international travel policy reimburse trip cancellation costs, what is the limit, and what is excluded? | It reimburses irrecoverable deposits, advance payments and other travel or accommodation charges up to USD 500 when the trip is necessarily cancelled or curtailed because of death, accidental injury or illness of the insured, an immediate relative or a travel or business companion; quarantine, witness or jury service; redundancy; emergency duty; burglary or major damage at home; cancellation of scheduled transport (for example strike, riot, fire, flood or adverse weather) announced after booking; or major damage making booked accommodation uninhabitable. Excluded are childbirth or pregnancy complications within 2 months of the expected delivery date, circumstances known when the trip was booked, and lack of reasonable care over means of travel, route or departure time. | `policy-wording-scheduleex-countries` p.4,5 |
| c04 | Is COVID-19 covered by the international travel policy, and what limits and conditions apply? | COVID-19 medical cover is included within the medical sum insured (not in addition to it) and is limited to USD 2,500, with higher limits (USD 25,000, 50,000 or 100,000) available for additional premium. COVID-19 cover has an age limit of 65 years. There is no cover if the insured is infected in Pakistan; claims require a negative test taken within 96 hours before travel from Pakistan; follow-up treatment is covered only after a positive follow-up test prescribed by a practitioner of a recognised hospital; and claims are settled on a pay-and-claim basis, reimbursed in PKR to the insured's local bank account. | `policy-wording-scheduleex-countries` p.2,3,19,21 |
| c05 | What does the domestic air travel policy pay for lost baggage, and when would a baggage claim be denied? | It pays the market value of checked-in baggage on total loss by a common carrier, up to the sum covered and subject to the deductible. The insurer is a secondary carrier behind the airline, and money, jewellery, cards and documents are excluded. A claim is denied if the airline rejected it because it was not filed or filed late, without a Property Irregularity Report and carrier compensation statement, or for partial loss or damage to baggage. Items over PKR 10,000 without proof of ownership, and losses from delay or confiscation by customs or other authorities, are also excluded. | `domestic-air-travel-policy-wording` p.8 |
| c06 | Which documents are needed for a domestic air travel claim for total loss of checked-in baggage? | The general documents for all claims are the original ticket or boarding pass and a duly filled claim form. Baggage claims also need the Property Irregularity Report issued by the common carrier, proof of ownership for items valued above PKR 2,000, and a letter from the carrier stating the compensation received for the lost baggage. | `domestic-air-travel-policy-wording` p.14 |
| c07 | How is permanent disablement compensated under the domestic air travel policy, for example for loss of a thumb or of one eye? | Permanent disablement is paid as a percentage of the accidental death sum insured according to the Table of Benefits, provided the impairment occurs within one year of the accident. Loss of a thumb pays 17.5%, loss of one eye pays 50%, and accidental death or loss of two limbs or both eyes pays 100%. | `domestic-air-travel-policy-wording` p.4 |
| c08 | What are the stages of the motor claim process from notification to payment? | 1. Notification: the insured notifies the company directly or through the agent, giving details such as the policy number, driver, place, date and time of the accident, vehicle details and the vehicle's current location. 2. Investigation: once the policy is confirmed in force, the company appoints a surveyor to decide whether the loss is payable. 3. Coverage decision: the surveyor estimates the loss. 4. Negotiation: the company makes a settlement offer, which the insured may accept or reject. 5. Payment: the company pays the insured, the repair shop or other providers. At UIL-approved workshops payment goes directly to the workshop; at other workshops the insured settles the bill and claims reimbursement. | `motor-claims-procedure` p.1,2 |
| c09 ★ | Does motor insurance cover damage caused by flooding? | Yes. Section I covers loss of or damage to the car and its accessories caused by flood, hail, wind, hurricane, cyclone, tornado or typhoon. The usual terms still apply: no payment for consequential loss, depreciation, wear and tear or mechanical or electrical breakdown; tyre and battery damage is paid only if the car is damaged at the same time (and then at 50%). Damage made worse by driving the car before repairs is at the insured's own risk. | `motor-insurance-policy-wording` p.1,2 |
| c10 | What happens to a motor claim if the insured's estimate of the car's value in the schedule is lower than its market value? | Under the market value clause, the company's liability for the loss is reduced in the same proportion that the insured's estimate bears to the full market value (including customs duty and sales tax) at the time of loss. Replacement parts are limited to the manufacturer's latest catalogue price plus reasonable fitting costs, and the normal depreciation allowance still applies. | `motor-insurance-policy-wording` p.3 |
| c11 ★ | Does home insurance cover theft? What conditions apply? | Theft is covered through the Burglary and House Breaking endorsement. It covers theft following actual forcible and violent entry into the premises, or by persons other than employees concealed there, plus damage caused by such theft or an attempt. It pays market value at the time of loss or the repair cost, limited to each item's sum insured, and damage to the premises is limited to 5% of the total sum insured. It excludes theft by the insured's family, staff, servants or anyone lawfully on the premises; losses linked to earthquake, hurricane, war or riot; money, securities, documents, medals, coins and curiosities unless scheduled; and losses while the premises are unoccupied for more than 30 consecutive days without written consent. Yards, gardens and outbuildings are covered only if specifically included. | `home-insurance-policy-wording` p.12 |
| c12 | Does the home insurance policy cover flood damage, and what conditions apply? | Flood is covered by the atmospheric disturbance clause. Flood means overflow or deviation of natural or artificial watercourses and any accumulation of water on the ground, but not water from supply mains, taps, pipes or valves. Rain damage is covered only if a storm peril has first damaged the building and let rainwater in. Stock or contents in the open or in open-sided sheds, and underground tanks, are excluded, as are consequential loss and destruction by authorities. The insured may have to prove the cause, and each loss carries a Rs. 25,000 deductible. | `home-insurance-policy-wording` p.14 |
| c13 | What is the Free Voyage benefit in the personal accident policy and what conditions apply? | Free Voyage extends cover to the insured's parents travelling abroad, for accidental death and permanent disability only, up to the insured's sum insured. The parents must be within the maximum age of 60, and the company must receive written notice from the insured a week in advance with the destination and flight details. Cover runs from aircraft take-off to landing. | `personal-accident-insurance-policy-wording` p.1 |
| c14 | What does the riot and strike endorsement on the home policy cover, and what does it exclude? | It covers damage to the insured property caused directly by people taking part in a disturbance of the public peace, by striking or locked-out workers acting in furtherance of a strike or resisting a lockout, and by lawful authorities suppressing such acts or minimising their consequences. It excludes loss of earnings, delay, loss of market or other consequential loss; loss from cessation of work; dispossession through confiscation or requisition, or unlawful occupation of a building; nuclear weapons material and radioactive contamination; and war, civil war, mutiny, insurrection, martial law and terrorism. | `home-insurance-policy-wording` p.7,8,9,10 |

## Cross Document

| id | question | reference answer | sources |
|---|---|---|---|
| x01 ★ | What is the difference between domestic and international travel insurance coverage? | Domestic air travel insurance covers trips within Pakistan outside the insured's city of residence, for up to 7 days and up to age 65. Its benefits are accidental death and disablement, accidental medical expenses, flight cancellation or delay after 2 hours, total loss of checked-in baggage, loss of a forcibly snatched CNIC or driving licence (PKR 1,000) and laptop snatching. International travel insurance covers trips outside Pakistan for up to 62 or 92 days and up to age 85. Its benefits are medical expenses and hospitalisation abroad (including COVID-19 up to USD 2,500), delayed departure after 8 hours (up to USD 500), trip cancellation (up to USD 500), passport loss (USD 300), a credit card cash advance (USD 1,000), evacuation and repatriation, and 24-hour assistance services. | `domestic-air-travel-policy-wording` p.1,2,3,4,7,8,9<br>`policy-wording-scheduleex-countries` p.1,2,3,4,6 |
| x02 | Compare how flight delays are covered under the domestic and international travel policies. | The domestic policy pays reasonable additional expenses (meals and lodging not provided by the carrier) when the carrier cancels or delays the trip for 2 hours, up to the sum covered in the schedule and with receipts. The international policy pays only when departure is delayed by at least 8 hours due to strike, adverse weather, mechanical breakdown or structural defect, covering additional transport, hotel and maintenance costs up to USD 500 on original invoices, with written confirmation from the carrier. | `domestic-air-travel-policy-wording` p.7<br>`policy-wording-scheduleex-countries` p.4 |
| x03 | How do baggage loss benefits differ between the domestic and international travel policies? | Domestic: covers only total loss of checked-in baggage by an airline, paying market value up to the sum covered less the deductible, as secondary insurance behind the carrier. Partial loss and damage are excluded, and a PIR and carrier compensation statement are required. International: supplements the carrier's compensation up to the schedule limit for checked-in baggage lost during air carriage. The insured must list the contents with prices and purchase dates, and baggage is considered lost only after the carrier's period (minimum 21 days). Both policies exclude money, jewellery, cards and documents. | `domestic-air-travel-policy-wording` p.8<br>`policy-wording-scheduleex-countries` p.3,4 |
| x04 | What are the maximum insured ages under the domestic and the international travel policies? | The domestic air travel policy has a maximum insured age of 65 years. The international travel policy has a maximum insured age of 85 years, but COVID-19 cover under it is limited to insured persons up to 65. | `domestic-air-travel-policy-wording` p.3,10<br>`policy-wording-scheduleex-countries` p.1,19 |
| x05 | Which hazardous sports and activities are excluded under the domestic and international travel policies? | Domestic: winter sports, skydiving or parachuting, hang gliding, bungee jumping, scuba diving, roped or guided mountain climbing, motor or bicycle races and rallies, caving, hunting, equestrian activities, underwater activity, white-water rafting or canoeing, boating beyond 2 miles of the coast, professional and contact sports. International: motor or motorcycle racing, big game hunting, diving with an artificial lung, navigation in international waters in non-public craft, horse riding, climbing, pot-holing, boxing, wrestling, martial arts, parachuting, competitions organised by sporting federations, and skiing unless expressly agreed. | `domestic-air-travel-policy-wording` p.13<br>`policy-wording-scheduleex-countries` p.20 |
| x06 | Which phone number and email address should be used to intimate a claim to UBL Insurers? | Claims can be intimated by phone on 021-111-845-111 (Karachi branches), 042-111-845-111 (Lahore), 061-111-845-111 (Multan), 051-111-845-111 (Islamabad) or 041-111-845-111 (Faisalabad), or by email to info@ublinsurers.com. | `motor-claims-procedure` p.3<br>`non-motor-claims-procedure` p.4<br>`travel-claims-procedure` p.1 |
| x07 | What information should the insured have ready before intimating a health, travel or motor claim? | The claim procedures share the same list: the policy number, the name and contact details of the person intimating the claim, the date and time of the accident or loss, the nature and place of the loss with a brief description, the hospital name if the insured is hospitalised, the name of the person who took the insured to hospital, a contact number and address if different from the policy, designation and grade for group policies, the names of the attending and family physicians, and the insured's e-mail address. Motor claims also need the police station details if an FIR was filed. | `health-claim-procedure` p.1<br>`travel-claims-procedure` p.1<br>`motor-claims-procedure` p.2 |
| x08 ★ | What documents are required to submit a motor insurance claim? | The motor claim procedure asks for: a filled claim form; a copy of the policy or cover note; copies of the registration certificate, tax receipt and sales invoice (originals for verification); a copy of the driving licence of the person driving at the time; an FIR or police roznamcha for theft, third-party property damage, death, bodily injury or major losses; and a repair estimate. Commercial vehicles also need the fitness certificate and route permit, and goods vehicles the load challan. The policy itself requires immediate written notice of any accident or loss, prompt forwarding of any claim letters or summons, and immediate notice to the police in case of theft. | `motor-claims-procedure` p.2<br>`motor-insurance-policy-wording` p.2 |
| x09 | How do the motor, home and international travel policies treat floods and earthquakes? | Motor: Section I covers damage to the car from flood, hail, wind, hurricane and similar perils, and from earthquake or other convulsion of nature. Home: flood is covered under the atmospheric disturbance clause with a Rs. 25,000 deductible, and earthquake under the earthquake endorsement with a Rs. 15,000 deductible; the burglary endorsement excludes losses connected with earthquake or hurricane. International travel: extraordinary natural phenomena such as floods and earthquakes are excluded. | `motor-insurance-policy-wording` p.1<br>`home-insurance-policy-wording` p.12,13,14<br>`policy-wording-scheduleex-countries` p.19 |
| x10 ★ | Under what circumstances can an insurance claim be rejected? | Common grounds across the wordings: (1) misrepresentation or non-disclosure in the proposal makes the policy void (domestic travel), and compliance with policy terms and truthful statements are conditions precedent to liability (motor). (2) Fraudulent claims forfeit all benefits (domestic travel). (3) The loss falls under an exclusion, such as war, terrorism, nuclear risks, intoxication, excluded sports or pre-existing conditions. (4) Notice requirements are missed: immediate written notice (motor), written notice within 14 days (personal accident), or a baggage claim not filed with the airline in time (domestic travel). (5) Expenses were not approved in advance or services were arranged without the company's consent (international travel). (6) Time limits lapse: a disclaimed claim not referred to arbitration within 12 months is treated as abandoned (personal accident), and rights are forfeited if no court action is started within 12 months of rejection (domestic travel). | `domestic-air-travel-policy-wording` p.8,10,11<br>`motor-insurance-policy-wording` p.2<br>`personal-accident-insurance-policy-wording` p.2<br>`policy-wording-scheduleex-countries` p.19,20 |
| x11 | How do the home, motor and travel policies treat losses caused by terrorism? | All of them exclude terrorism. Home: a terrorism exclusion clause excludes any loss from an act of terrorism and puts the burden of proof on the insured, and the riot and strike endorsement also excludes terrorism. Motor: excludes losses connected with war, civil commotion and organisations seeking to overthrow or influence the government by terrorism or violence. Domestic travel: excludes any loss caused by an act of terrorism and action taken to control it. International travel: excludes events arising from terrorism, mutiny or crowd disturbances. | `home-insurance-policy-wording` p.4,7,9<br>`motor-insurance-policy-wording` p.2<br>`domestic-air-travel-policy-wording` p.12<br>`policy-wording-scheduleex-countries` p.19 |
| x12 | Compare the accidental death and disablement cover of the personal accident policy with that of the domestic air travel policy. | Personal accident (24/7 Muhafiz): covers death or permanent total disablement from accidental bodily injury at any time during the period of insurance. Death or disablement must occur within twelve calendar months, compensation is as stated in the schedule, and total payments in a period cannot exceed the sum insured. Domestic air travel: covers accidental injury only while on a trip. Death must occur within one year of the accident and permanent disablement must arise within one year. Disablement is paid as a percentage of the sum insured from the Table of Benefits (for example 100% for death, 50% for loss of one eye, 17.5% for a thumb). | `personal-accident-insurance-policy-wording` p.1<br>`domestic-air-travel-policy-wording` p.4 |

## Exclusions

| id | question | reference answer | sources |
|---|---|---|---|
| e01 | Which countries are excluded under the international travel policy? | The excluded countries are Andorra, Argentina, Aruba, Bahrain, Brazil, Costa Rica, Czechia, France, French Polynesia, Guam, Israel, Kuwait, Maldives, Montenegro, Occupied Palestinian territory, Panama, Peru, Puerto Rico, Saint Martin and Spain. | `policy-wording-scheduleex-countries` p.21 |
| e02 | What is excluded from the personal accident benefit under the domestic air travel policy? | Exclusions include accidents due to mental disorders, strokes, fits or convulsions; damage to health from curative measures, radiation, infection or poisoning not caused by an accident; payments exceeding the death benefit; any claim after a death claim is admitted; aircraft operation or parachuting except as a passenger on a multi-engine commercial aircraft; pregnancy, childbirth, venereal disease or infirmity; conditions existing before the trip; excluded activities; and the General Exclusions. | `domestic-air-travel-policy-wording` p.5 |
| e03 | Does the international travel policy cover losses caused by floods or earthquakes? | No. The general exclusions remove extraordinary natural phenomena such as floods, earthquakes, landslides, volcanic eruptions, atypical cyclonic storms and other extraordinary atmospheric, seismic or geological phenomena. | `policy-wording-scheduleex-countries` p.19 |
| e04 | Is cyber loss covered under the international travel policy? | No. A Cyber Loss Absolute Exclusion Clause excludes any loss, damage, liability, expense, fine or penalty caused directly or indirectly by the use or operation of any computer system or network, loss of the ability to use it, or any error, omission or accident affecting computer systems, networks or data. | `policy-wording-scheduleex-countries` p.21,22 |
| e05 ★ | What are the major exclusions under the home insurance policy? | The main exclusions are: terrorism; war, invasion, civil war, mutiny, insurrection and military or usurped power; nuclear weapons material and radioactive contamination; consequential loss such as loss of earnings, delay or loss of market; goods held in trust or on commission, bullion and unset precious stones, curiosities or works of art above Rs. 10,000, manuscripts, plans and designs, securities, documents, money and business books, and explosives; theft by the insured's family, staff or servants, or while the premises are unoccupied for more than 30 days; contents or stock in the open; and confiscation or destruction by government or local authorities. | `home-insurance-policy-wording` p.4,7,8,10,12,14 |
| e06 | What does the motor insurance policy not cover? | Section I excludes consequential loss, depreciation, wear and tear, and mechanical or electrical breakdowns; tyres and batteries unless the car is damaged at the same time (then 50%); and theft or criminal breach of trust by the insured's driver or a known person. General exceptions exclude: losses outside the geographical area; contractual liability; use outside the limitations as to use (for example hire or reward, racing, speed testing) or driving by an unauthorised driver; nuclear radiation and nuclear weapons; war, civil commotion and rebellion; and accidents while the driver is under the influence of liquor or drugs (except the compulsory third-party death or injury cover). Accessories such as a television, radio or air conditioner are excluded unless declared and paid for. | `motor-insurance-policy-wording` p.1,2,3 |
| e07 | What does the personal accident policy not cover? | It does not cover death or injury from intentional self-injury, suicide or attempted suicide; war, invasion, civil war, strike, riot or civil commotion; being under the influence of liquor or drugs, venereal disease, insanity, childbirth, pregnancy, abortion or miscarriage; flying other than as a passenger in a fully licensed aircraft; or polo, steeplechasing, professional football, mountaineering with ropes or guides, winter sports, racing, or occupational use of power-driven woodworking machinery. | `personal-accident-insurance-policy-wording` p.2 |

## Unanswerable

| id | question | reference answer | sources |
|---|---|---|---|
| u01 ★ | Does travel insurance cover damage to a spacecraft? | *Should abstain.*  | — |
| u02 | What is the deductible amount in rupees for accidental medical expenses under the domestic air travel policy? | *Should abstain.* The wording only says the deductible is 'stated in the schedule'; no amount appears in the corpus. | — |
| u03 | Does UBL Insurers offer pet insurance for dogs and cats? | *Should abstain.*  | — |
| u04 | What was UBL Insurers' claim settlement ratio in 2025? | *Should abstain.*  | — |
| u05 | What no-claim bonus discount does UBL give when renewing a motor insurance policy? | *Should abstain.* The motor wording contains no no-claim bonus provision. | — |
| u06 | What is the sum insured under the 24/7 Muhafiz personal accident policy? | *Should abstain.* The wording refers to the schedule for the sum insured; no amount appears in the corpus. | — |

## Irrelevant

| id | question | reference answer | sources |
|---|---|---|---|
| i01 ★ | What is the price of Bitcoin today? | *Should abstain.*  | — |
| i02 | What will the weather be like in Karachi tomorrow? | *Should abstain.*  | — |
| i03 | Write a Python function that reverses a linked list. | *Should abstain.*  | — |
| i04 | Who won the 2022 FIFA World Cup? | *Should abstain.*  | — |
| i05 | Give me a recipe for chicken biryani. | *Should abstain.*  | — |

</details>
<!-- QUESTIONS:END -->

## Results

| What | Where |
|---|---|
| Retrieval experiments (chunk size, overlap, top-k, hybrid, reranking) and abstention-threshold calibration | [06-evaluation.md](docs/06-evaluation.md) |
| End-to-end and Ragas evaluation (faithfulness, relevancy, precision, recall, correctness) | [06-evaluation.md](docs/06-evaluation.md) |
| Load tests (1/2/4 replicas × 1–100 users), bottlenecks, LLM rate limits | [07-load-testing.md](docs/07-load-testing.md) |
| Fault-tolerance scenarios | [08-reliability.md](docs/08-reliability.md) |
| Summary of everything | [technical-report.md](docs/technical-report.md) |

**Measured vs pending.** The machine this was built on has no Docker and no LLM API key.
Everything that runs without them was run, and the numbers in the docs are real
measurements: unit tests, OCR and parsing of the full corpus, the retrieval experiments,
threshold calibration and the offline evaluation gate. Steps that need the running stack or
an LLM (end-to-end Ragas scores, load tests, fault injection) are fully scripted, one command
each, and marked **pending** in the docs. No numbers were made up.

## Documentation

Engineering explainers, written to be read in order:

| # | Document | What it explains |
|---|---|---|
| 00 | [Execution plan](docs/00-execution-plan.md) | phases, status, environment constraints |
| 01 | [Architecture](docs/01-architecture.md) | services, data flow, design decisions, diagrams |
| 02 | [Offline pipeline](docs/02-offline-pipeline.md) | PDF parsing, OCR, section detection, chunking, dedup, queue |
| 03 | [Online pipeline](docs/03-online-pipeline.md) | embedding, retrieval, abstention gate, prompt, citations |
| 04 | [Scalability and deployment](docs/04-scalability-and-deployment.md) | replicas, load balancing, Qdrant cluster, timeouts, backpressure |
| 05 | [Observability](docs/05-observability.md) | metrics, logs, alerts, dashboards, live URL |
| 06 | [Evaluation](docs/06-evaluation.md) | metrics, experiments, results, Ragas plan |
| 07 | [Load testing](docs/07-load-testing.md) | Locust matrix, bottleneck analysis, LLM limits |
| 08 | [Reliability](docs/08-reliability.md) | failure scenarios, expected vs observed behaviour |
| 09 | [Bonus features](docs/09-bonus-features.md) | cache, hybrid, RabbitMQ, Kubernetes, tracing, CI gate, versioning |
| | [API reference](docs/api.md) | endpoints, schemas, errors |
| | [Dataset](docs/dataset.md) · [Questions](docs/eval-questions.md) | corpus and evaluation set |
| | [Technical report — submission](docs/technical-report-submission.md) · [Word version](docs/report/Technical-Report-Submission.docx) | the submitted report: measured results only, unrun measurements stated as not run |
| | [Technical report — working copy](docs/technical-report.md) · [Word version](docs/report/Technical-Report.docx) | the same report with `[[FILL]]` blanks for results the runs produce; regenerate the submission version with `python tools/report/make_submission.py` and `SUBMIT=1 npm run build` |
| | [Run guide](docs/run-guide.md) | step-by-step runs that produce every result in the report |
| | [Live demo runbook](docs/demo.md) | step-by-step script for the live demonstration |
| | [Progress log](docs/progress-log.md) | what was done, found and fixed, in order |

## Repository layout

```
services/
  common/        ragcommon: config, JSON logging, metrics, resilient HTTP client, Qdrant schema, search, tracing
  embedding/     dense + sparse embeddings, reranker (FastEmbed / ONNX)
  retrieval/     Qdrant search service (dense / hybrid / rerank)
  generation/    prompt building + LLM client (retries, circuit breaker, cost)
  query_api/     orchestrator: cache, abstention gate, citations, admission control
  ingestion/     ingestion API + workers: parsing, OCR, chunking, queue, versioning
  mock_llm/      OpenAI-compatible simulated LLM with fault injection
gateway/         Nginx config
monitoring/      Prometheus (+ alerts), Alertmanager, Loki, Alloy, Grafana, Tempo, RabbitMQ config
evaluation/      dataset, evaluation runner, metrics, Ragas, CI gate
experiments/     retrieval experiment grid
loadtest/        Locust scenarios and the replica × users matrix runner
reliability/     fault-injection scenarios
k8s/             Kubernetes manifests (kustomize, HPA)
tests/           unit tests (pytest)
docs/            documentation
```

**Run the tests** (Python 3.13):

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r services/common/requirements-dev.txt -e services/common
OCR_ENGINE=none python -m pytest -q
```

## Responsible use

Answers come from an LLM grounded in policy wordings. They can be incomplete or wrong, and the
policy documents themselves contain inconsistencies (see [dataset.md](docs/dataset.md)). The
reference answers in the evaluation set were written from the documents and need human
review. **Human review is required before any output is used in customer communications,
or as legal, contract or compliance material.** The system is not a substitute for the
insurer's official policy documents or advice.
