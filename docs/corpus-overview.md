# Corpus overview — aggregate only

**This file exists so queries can be written without reading any document.**

Everything here is a group-by over `manifests/corpus-manifest.json`: counts, date range, length distribution. **No individual document is described.** In particular the manifest's per-document `subject` lines are deliberately not reproduced — a subject line summarises one document, so a query written from it is a query that document is guaranteed to answer. That is the same failure as lifting from body text, only weaker and easier to commit by accident.

See [labelling-protocol.md](labelling-protocol.md) §2a for what may and may not be consulted when writing queries.

**6,835 documents · 21,203,291 words · 2024-01-02 to 2024-03-29 · 114 agencies**

## Document types

| Type | Meaning | Documents |
|---|---|---|
| `NOTICE` | notice | 5,615 |
| `RULE` | final rule | 706 |
| `PRORULE` | proposed rule | 467 |
| `PRESDOCU` | presidential document | 47 |

**47 documents carry no issuing agency**, and they are exactly the 47 presidential documents — the same 47 that carry a synthesized id, because presidential documents have no FR Doc number and no issuing agency. Verified as one identical set of 47, not three counts that happen to match.

## Length distribution

- median **829** words, mean 3,102
- shortest 51, longest 648,112
- **72.9%** over 500 words, 22.6% over 2,000

## Issuing bodies, by document count

| Agency | Documents |
|---|---|
| Department Of Health And Human Services | 892 |
| Department Of Commerce | 718 |
| Department Of Transportation | 558 |
| Department Of Energy | 536 |
| Securities And Exchange Commission | 501 |
| Department Of The Interior | 445 |
| Environmental Protection Agency | 277 |
| Department Of Homeland Security | 251 |
| Department Of The Treasury | 236 |
| Department Of Agriculture | 171 |
| Department Of Justice | 166 |
| Department Of Defense | 163 |
| Department Of Labor | 142 |
| Federal Communications Commission | 140 |
| Department Of Education | 118 |
| Department Of Veterans Affairs | 103 |
| International Trade Commission | 99 |
| Department Of Housing And Urban Development | 86 |
| Nuclear Regulatory Commission | 84 |
| Federal Reserve System | 81 |
| Postal Service | 78 |
| Small Business Administration | 75 |
| Department Of State | 68 |
| Commission On Civil Rights | 67 |
| Postal Regulatory Commission | 48 |
| National Science Foundation | 45 |
| Federal Trade Commission | 36 |
| General Services Administration | 35 |
| Federal Maritime Commission | 30 |
| National Foundation On The Arts And The Humanities | 30 |
| Commodity Futures Trading Commission | 28 |
| Surface Transportation Board | 27 |
| Committee For Purchase From People Who Are Blind Or Severely Disabled | 27 |
| Federal Election Commission | 25 |
| Office Of Personnel Management | 25 |
| Consumer Product Safety Commission | 24 |
| National Aeronautics And Space Administration | 23 |
| Federal Deposit Insurance Corporation | 20 |
| Agency For International Development | 18 |
| Library Of Congress | 16 |
| National Archives And Records Administration | 15 |
| Corporation For National And Community Service | 15 |
| Consumer Financial Protection Bureau | 14 |
| Social Security Administration | 13 |
| Susquehanna River Basin Commission | 12 |
| Pension Benefit Guaranty Corporation | 10 |
| National Credit Union Administration | 10 |
| Unified Carrier Registration Plan | 10 |
| Peace Corps | 8 |
| Legal Services Corporation | 8 |
| Export-Import Bank | 8 |
| Office Of Management And Budget | 8 |
| Federal Financial Institutions Examination Council | 7 |
| Federal Housing Finance Agency | 7 |
| Election Assistance Commission | 7 |
| Railroad Retirement Board | 6 |
| Farm Credit Administration | 6 |
| Office Of The United States Trade Representative | 6 |
| Federal Retirement Thrift Investment Board | 6 |
| Office Of Government Ethics | 5 |
| Equal Employment Opportunity Commission | 5 |
| Neighborhood Reinvestment Corporation | 5 |
| Government Accountability Office | 4 |
| Federal Labor Relations Authority | 4 |
| Judicial Conference Of The United States | 3 |
| Commission Of Fine Arts | 3 |
| Farm Credit System Insurance Corporation | 3 |
| U.S.-China Economic And Security Review Commission | 3 |
| Selective Service System | 3 |
| Federal Accounting Standards Advisory Board | 3 |
| Federal Mine Safety And Health Review Commission | 3 |
| International Development Finance Corporation | 2 |
| Committee For The Implementation Of Textile Agreements | 2 |
| National Transportation Safety Board | 2 |
| United States Institute Of Peace | 2 |
| Architectural And Transportation Barriers Compliance Board | 2 |
| Tennessee Valley Authority | 2 |
| Advisory Council On Historic Preservation | 2 |
| Department Of Transporation | 2 |
| Merit Systems Protection Board | 2 |
| The Presidio Trust | 2 |
| Joint Board For The Enrollment Of Actuaries | 2 |
| Morris K. Udall And Stewart L. Udall Foundation | 2 |
| Millennium Challenge Corporation | 2 |
| Trade And Development Agency | 1 |
| Science And Technology Policy Office | 1 |
| Administrative Conference Of The United States | 1 |
| National Foundation On The Arts And Humanities | 1 |
| National Labor Relations Board | 1 |
| Regulatory Information Service Center | 1 |
| Nuclear Waste Technical Review Board | 1 |
| Executive Office Of The President | 1 |
| Federal Permitting Improvement Steering Council | 1 |
| U.S. International Development Finance Corporation | 1 |
| American Battle Monuments Commission | 1 |
| Council On Environmental Quality | 1 |
| Office Of Science And Technology Policy | 1 |
| Delaware River Basin Commission | 1 |
| National Council On Disability | 1 |
| Council Of The Inspectors General On Integrity And Efficiency | 1 |
| National Foundation Of The Arts And The Humanities | 1 |
| Defense Nuclear Facilities Safety Board | 1 |
| African Development Foundation | 1 |
| Institute Of American Indian And Alaska Native Culture And Arts Development | 1 |
| Department Of Health And Human Service | 1 |
| Northern Border Regional Commission | 1 |
| United States Agency For Global Media | 1 |
| Office Of The Director Of National Intelligence | 1 |
| International Broadcasting Advisory Board | 1 |
| State Justice Institute | 1 |
| Department Of Commerce: | 1 |
| Department Of Treasury | 1 |
| Bureau Of Consumer Financial Protection | 1 |
| Inter-American Foundation | 1 |
