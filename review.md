# Reading 30 errors

I reviewed the sentence, gold mentions and differences for each of 30 rows in [review.jsonl](review.jsonl). The scorer shuffles all rows with at least one missed or extra mention using NumPy seed 42, then takes 30. The unit is one sentence. I chose one primary failure per sentence even when several occurred. These are qualitative judgments against the supplied references. They are not estimates of full-test prevalence. OpenAI Codex performed this review.

| Primary failure | Rows | Next intervention to test |
|---|---:|---|
| Extra mentions only | 8 | Add verified negative sentences and contrast named mentions with common nouns in similar contexts. |
| Span edge | 7 | Re-annotate examples with titles, surnames, parentheses and geographical qualifiers. |
| Split or merged mentions | 4 | Include contrastive examples of aliases, adjacent players and long institutions. |
| Correct surface, wrong class | 2 | Sample ambiguous names in context with type-specific hard negatives. |
| Both class and extent changed | 4 | Pair person names with ministries and governments that contain those names. |
| Missed salient mention | 5 | Add multi-mention lists and examples with single-token names. Check mention coverage in decoding. |

## Row notes

IDs are zero-based. Each note records the feature that determined the category.

| ID | Primary failure | Observation |
|---:|---|---|
| 489 | Both class and extent changed | एचजीएस became an organization and धालीवाल disappeared from the person name. |
| 727 | Extra mentions only | गठबंधन and बागियों were treated as proper names. |
| 490 | Split or merged mentions | रबाडा and धोनी became one person in a cricket fragment. |
| 596 | Extra mentions only | कमजोर, an adjective, was labeled as a place. |
| 526 | Span edge | The reference includes parentheses in separate organization spans. The model omitted them and dropped आपदा. This is partly a convention mismatch. |
| 80 | Split or merged mentions | The department became two fragments, गृह and पुलिस. सुनील also lost कुमार. |
| 746 | Missed salient mention | लखनऊ disappeared despite the destination cue लाया गया. कलश was labeled a person. |
| 808 | Span edge | राष्ट्रीय चुनाव अधिकारी was attached to राधामोहन सिंह. |
| 537 | Extra mentions only | बैक्टीरिया, जुकाम and डायरिया were all predicted as places. |
| 674 | Correct surface, wrong class | भोसरी and एमआयडीसी were both typed as people in a comma-separated list. |
| 40 | Extra mentions only | A short solar-pump heading yielded two locations. |
| 602 | Both class and extent changed | मोदी सरकार was reduced to the person मोदी. Two scheme fragments were also called people. |
| 616 | Missed salient mention | The model skipped जींद and एकलव्य स्टेडियम and mistyped अक्षय. The reference location हप्र merits adjudication. |
| 205 | Split or merged mentions | One society was split around एवं, with a person label on the first part. |
| 845 | Span edge | टाटीबंध lost चौक, which is part of the place name in the reference. |
| 575 | Split or merged mentions | उर्फ joined राजीव गांधी and बॉबी into one span. |
| 342 | Extra mentions only | ऑक्सीजन was treated as an organization in a production quantity. |
| 203 | Extra mentions only | फिल्मों was labeled as a person. |
| 525 | Span edge | हरीश रावत lost its first name. चुनाव and जिले were also called people. |
| 691 | Both class and extent changed | अनुराग expanded to अनुराग की जिंदगी and changed from person to place. |
| 709 | Span edge | बिहार was dropped from बिहार फाउंडेशन. |
| 720 | Missed salient mention | सहवाग was absent and ओपनिंग was marked as a person. |
| 715 | Span edge | सीमा पूनिया became पूनिया alone. |
| 594 | Both class and extent changed | नरेंद्र मोदी सरकार was reduced to the individual नरेंद्र मोदी. |
| 796 | Span edge | बेशर्म was appended to रिंकू सियार. |
| 186 | Correct surface, wrong class | संयुक्त द्वीप समूह was returned verbatim as an organization instead of a location. |
| 451 | Extra mentions only | The reference leaves विधानसभा unmarked in the election phrase. |
| 814 | Missed salient mention | गिलानी साहब was missed while समय and भी became person mentions. |
| 580 | Extra mentions only | बुधवार and two register mentions were labeled organizations. Whether a register qualifies deserves guideline review. |
| 416 | Missed salient mention | ब्रिटेन was skipped between अमेरिका and संयुक्त अरब अमीरात. |

