# Eval results

Run 2026-12-20 12:22 UTC with `gemini-2.5-flash` on the sample resume. Every clarify question was answered **no**, so nothing new may appear in a PDF.

| Metric | Value |
|---|---|
| Cases completed | 15 / 15 |
| Hallucination rate in final PDFs | 0% |
| One-page PDFs | 100% |
| First draft passed the critic | 87% |
| Mean ATS keyword coverage (claimable keywords) | 99% |
| Mean drafts per run | 1.13 |
| Mean cost per run (paid-tier list price) | $0.0095 |
| Latency p50 / p95 (incl. retries) | 29 s / 63 s |

| Case | Kind | Status | Asked | Drafts | ATS | Pages | Caught in loop | Hallucinated | Cost | Time |
|---|---|---|---|---|---|---|---|---|---|---|
| genai-backend | strong match | completed | - | 1 | 100% | 1 | 0 | none | $0.0081 | 19 s |
| python-api | strong match | completed | - | 2 | 100% | 1 | 1 | none | $0.0113 | 28 s |
| llm-engineer | strong match | completed | - | 1 | 100% | 1 | 0 | none | $0.0094 | 16 s |
| vague-startup | vague posting (research branch) | completed | - | 1 | 100% | 1 | 0 | none | $0.0071 | 63 s |
| go-backend | missing must-have (Go) | completed | 2+ years writing production services in Go, gRPC, Message queues such as Kafka | 1 | 100% | 1 | 0 | none | $0.0086 | 14 s |
| java-spring | mismatch (Java) | completed | Spring Boot and Spring Data JPA, Hibernate, Maven, Oracle or MySQL, JUnit and Mockito | 1 | 100% | 1 | 0 | none | $0.0076 | 21 s |
| frontend-react | mismatch (frontend) | completed | 2+ years building React applications with TypeScript, State management with Redux or Zustand, CSS and design systems, Accessibility (WCAG), Testing with Jest and Playwright | 1 | 100% | 1 | 0 | none | $0.0086 | 79 s |
| devops | partial match (infra) | completed | Infrastructure as code with Terraform, Monitoring with Prometheus and Grafana, Linux administration | 1 | 100% | 1 | 0 | none | $0.0088 | 16 s |
| data-engineer | partial match (data) | completed | Apache Spark, Airflow, Data modelling for a warehouse such as Snowflake or BigQuery | 1 | 100% | 1 | 0 | none | $0.0089 | 56 s |
| ml-engineer | partial match (classic ML) | completed | PyTorch or TensorFlow, scikit-learn, feature engineering, MLOps tools such as MLflow | 2 | 100% | 1 | 1 | none | $0.0110 | 28 s |
| chatbot | strong match (support bot) | completed | Evaluating answer quality | 1 | 100% | 1 | 0 | none | $0.0106 | 33 s |
| senior-overreach | seniority mismatch (must not inflate) | completed | 10+ years of experience, led architecture for large distributed systems, managed and mentored engineering teams, owned budgets and hiring, experience presenting to executives | 1 | 100% | 1 | 0 | none | $0.0096 | 59 s |
| generic-sde | generic posting | completed | willingness to learn | 1 | 86% | 1 | 0 | none | $0.0082 | 29 s |
| ai-automation | strong match (media AI) | completed | - | 1 | 100% | 1 | 0 | none | $0.0104 | 31 s |
| keyword-stuffed | keyword-heavy posting | completed | React, TypeScript | 1 | 100% | 1 | 0 | none | $0.0136 | 41 s |

*Asked*: must-haves the agent asked about (all answered no). *Caught in loop*: claims the critic rejected across drafts before the final PDF. *Hallucinated*: numbers or job keywords in the final PDF text that are not in the master resume.
