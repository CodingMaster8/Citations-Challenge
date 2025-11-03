# Referenced

## Task Description

You are given a summary paragraph about a person based on their original biographical data. Your task is to enrich this summary by adding relevant details from researched articles. All enriched facts must be properly cited with footnotes.

- Don't cite facts from the original data, even if they also appear in researched articles.
- Use standard footnote notation with superscript numbers [1], [2], etc.

## Example

**Input Summary (contains ALL original facts):**
Heidelinde Kuhl was born on February 25, 1999, and is 26 years old. She lives in Cuxhaven, Italien, at Krystyna-Gumprich-Platz 1/4, 06960 Rudolstadt. Her phone number is (08240) 44926 and her email is cweinhold@example.org. She currently works as a Chemist at Langern, where she applies her analytical skills to improve chemical processes. She holds a BS in Mathematics from Adolph University, which plays a crucial role in her analytical approach to chemistry. Heidelinde is passionate about evolving ideas in the industry and frequently engages with professional networks focused on sustainable practices. Recently, she was featured in a discussion panel regarding the future of chemical syndicates, and completed a project that significantly reduced waste through process re-engineering.

**Researched Articles:** 7 articles about Heidelinde (LinkedIn, company blog, news article, interview)

**Enriched Output:**

Heidelinde Kuhl was born on February 25, 1999, and is 26 years old. She lives in Cuxhaven, Italien, at Krystyna-Gumprich-Platz 1/4, 06960 Rudolstadt. Her phone number is (08240) 44926 and her email is cweinhold@example.org. She currently works as a Chemist at Langern[1], where she applies her analytical skills to improve chemical processes[2]. She holds a BS in Mathematics from Adolph University[3], which plays a crucial role in her analytical approach to chemistry[4]. Heidelinde is passionate about evolving ideas in the industry[5] and frequently engages with professional networks focused on sustainable practices[6]. Recently, she was featured in a discussion panel regarding the future of chemical syndicates[7], and completed a project that significantly reduced waste through process re-engineering[8].

**Footnotes:**
[1] https://www.linkedin.com/in/heidelindekuhl
[2] https://www.linkedin.com/in/heidelindekuhl
[3] https://www.langern.com/blog/meet-our-team/heidelinde-kuhl
[4] https://www.chemicaljournal.com/article/2023/heidelinde-kuhl-young-innovators
[5] https://www.linkedin.com/in/heidelindekuhl
[6] https://www.linkedin.com/in/heidelindekuhl
[7] https://www.chemicaljournal.com/article/2023/heidelinde-kuhl-young-innovators
[8] https://www.scienceinterviews.com/heidelinde-kuhl-innovating-chemistry

## Evaluation

Write an eval script that uses LLM-as-judge to review how accurate the footnotes are and track your progress.


##
bunch of sources from across the internet, hwo do we know if the people or sources are the same person, merge a bunch of people together into a source of truth 