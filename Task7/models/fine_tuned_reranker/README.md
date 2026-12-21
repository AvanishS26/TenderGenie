---
tags:
- sentence-transformers
- cross-encoder
- reranker
- generated_from_trainer
- dataset_size:441
- loss:BinaryCrossEntropyLoss
base_model: cross-encoder/ms-marco-MiniLM-L-6-v2
pipeline_tag: text-ranking
library_name: sentence-transformers
---

# CrossEncoder based on cross-encoder/ms-marco-MiniLM-L-6-v2

This is a [Cross Encoder](https://www.sbert.net/docs/cross_encoder/usage/usage.html) model finetuned from [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) using the [sentence-transformers](https://www.SBERT.net) library. It computes scores for pairs of texts, which can be used for text reranking and semantic search.

## Model Details

### Model Description
- **Model Type:** Cross Encoder
- **Base model:** [cross-encoder/ms-marco-MiniLM-L-6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L-6-v2) <!-- at revision 233902d25c440f23af6f7d6e94d2946bac0bee0a -->
- **Maximum Sequence Length:** 512 tokens
- **Number of Output Labels:** 1 label
- **Supported Modality:** Text
<!-- - **Training Dataset:** Unknown -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Documentation:** [Sentence Transformers Documentation](https://sbert.net)
- **Documentation:** [Cross Encoder Documentation](https://www.sbert.net/docs/cross_encoder/usage/usage.html)
- **Repository:** [Sentence Transformers on GitHub](https://github.com/huggingface/sentence-transformers)
- **Hugging Face:** [Cross Encoders on Hugging Face](https://huggingface.co/models?library=sentence-transformers&other=cross-encoder)

### Full Model Architecture

```
CrossEncoder(
  (0): Transformer({'transformer_task': 'sequence-classification', 'modality_config': {'text': {'method': 'forward', 'method_output_name': 'logits'}}, 'module_output_name': 'scores', 'architecture': 'BertForSequenceClassification'})
)
```

## Usage

### Direct Usage (Sentence Transformers)

First install the Sentence Transformers library:

```bash
pip install -U sentence-transformers
```

Then you can load this model and run inference.
```python
from sentence_transformers import CrossEncoder

# Download from the 🤗 Hub
model = CrossEncoder("cross_encoder_model_id")
# Get scores for pairs of inputs
pairs = [
    ['What are the contract period, minimum average annual turnover, past experience required, and payment timeline for Bid GEM/2026/B/8375866?', "बड ववरण/Bid Details बड बंद होने क तार ख/समय /Bid End Date/Time 14-12-2026 11:00:00 बड खुलने क तार ख/समय /Bid Opening Date/Time 15-12-2026 11:00:00 बड पेशकश वैधता (बंद होने क तार ख से)/Bid Offer Validity (From End Date) 90 (Days) मं ालय/रा!य का नाम/Ministry/State Name Ministry Of Steel वभाग का नाम/Department Name Rashtriya Ispat Nigam Limited संगठन का नाम/Organisation Name Rashtriya Ispat Nigam Limited काया%लय का नाम/Office Name Visakhapatnam Steel Plant िशकायत िनवारण के संपक% ववरण/ Contact details of Grievance redressal HOD Email id :hodmm@vizagsteel.com Buyer Email id: battulajeevani20@vizagsteel.com व'तु (ेणी /Item Category Goods Transport Services - Per MT - Road Transportation of steel materials from RINL Hyderabad Conversion to RINL Stockyard Kochi; trailor; 40 feet long steel vehicle अनुबंध अविध /Contract Period 6 Month(s) पछले 3 व-ीय वष/ का बडर का 0यूनतम औसत वा ष%क व-ीय टन%ओवर/Minimum Average Annual Turnover of the bidder (For the last 3 Financial Years) 20 Lakh (s) उ0ह ं/समान सेवा के िलए अपे78त वगत अनुभव के वष%/Years of Past Experience Required for same/similar service 3 Year (s) टन%ओवर पा ता मानदंड/Turnover eligibility criteria To be verified by the buyer at the time of technical evaluation एमएसएमई के िलए अनुभव के वष/ और टन%ओवर से छूट :दान क गई है/MSE Relaxation for Years of Experience and Turnover No 'टाट%अप के िलए अनुभव के वष/ और टन%ओवर से छूट :दान क गई है /Startup Relaxation for Years of Experience and Turnover No व;ेता से मांगे गए द'तावेज़/Document required from seller Experience Criteria,Bidder Turnover,Certificate (Requested in ATC) *In case any bidder is seeking exemption from Experience / Turnover Criteria, the supporting documents to prove his eligibility for exemption must be uploaded for evaluation by the buyer बड सं=या/Bid Number: GEM/2026/B/8375866 >दनांक /Dated: 10-12-2026 बड द'तावेज़ / Bid Document 1 / 7 Eया आप िन वदाकारG Hारा अपलोड >कए गए द'तावेज़G को िन वदा मI भाग लेने वाले सभी िन वदाकारG को >दखाना चाहते हK? संदभ% मेनू है/Do you want to show documents uploaded by bidders to all bidders participated in bid? No बड लगाने क समय सीमा 'वतः नह ं बढ़ाने के िलए आवOयक बड क सं=या। / Minimum number of bids required to disable automatic bid extension 3 >दनG क सं=या, 7जनके िलए बड लगाने क समय-सीमा बढ़ाई जाएगी। / Number of days for which Bid would be auto-extended 3 ऑटो एEसटIशन अिधकतम >कतनी बार >कया जाना है। / Number of Auto Extension count 1 बड से Tरवस% नीलामी स>;य >कया/Bid to RA enabled Yes Tरवस% नीलामी योUयता िनयम/RA Qualiﬁcation Rule H1-Highest Priced Bid Elimination ;ेता के िलए उपलVध आईट सी/ITC available to buyer Yes लागू आरसीएम/RCM Applicable Yes बड का :कार/Type of Bid Two Packet Bid तकनीक मूWयांकन के दौरान तकनीक 'पYीकरण हेतु अनुमत समय /Time allowed for Technical Clarifications during technical evaluation 2 Days Payment Timelines Payments shall be made to the Seller within 15 days of issue of service delivery acceptance certificate (SDAC) and on-line submission of bills (This is in supersession of 10 days time as provided in clause 12 of GeM"],
    ['What is the route, vehicle type and size, total quantity in MT, and GST Reverse Charge Mechanism (RCM) rate for the RINL transportation tender?', "1 *********** ***********BHATINDA 2004 15 Acid (Hमशः (ेणी 1 और (ेणी 2 के 'थानीय आपूित%कता% के jप म* अह%ता 5ाk करने के िलए आवPयक/Minimum 50% and 20% Local Content required for qualifying as Class 1 and Class 2 Local Supplier respectively) तकनीक विश Yयाँ /Technical Specifications Specification Document View File BOQ Detail Document View File Advisory-Please refer attached BOQ document for detailed consignee list and delivery period. परे षती/0रपो?टlग अिधकार तथा मा ा/Consignees/Reporting Officer and Quantity 8 / 15 H.सं./S.N o. परे षती/0रपो?टlग अिधकार /Consignee Reporting/Officer पता/Address मा ा /Quantity ?डलीवर के ?दन/Delivery Days 1 *********** ***********BHATINDA 2004 15 Toilet Cleaning Brush (Hमशः (ेणी 1 और (ेणी 2 के 'थानीय आपूित%कता% के jप म* अह%ता 5ाk करने के िलए आवPयक/Minimum 50% and 20% Local Content required for qualifying as Class 1 and Class 2 Local Supplier respectively) तकनीक विश Yयाँ /Technical Specifications Specification Document View File BOQ Detail Document View File Advisory-Please refer attached BOQ document for detailed consignee list and delivery period. परे षती/0रपो?टlग अिधकार तथा मा ा/Consignees/Reporting Officer and Quantity H.सं./S.N o. परे षती/0रपो?टlग अिधकार /Consignee Reporting/Officer पता/Address मा ा /Quantity ?डलीवर के ?दन/Delivery Days 1 *********** ***********BHATINDA 2004 15 Mopper Pochha (Hमशः (ेणी 1 और (ेणी 2 के 'थानीय आपूित%कता% के jप म* अह%ता 5ाk करने के िलए आवPयक/Minimum 50% and 20% Local Content required for qualifying as Class 1 and Class 2 Local Supplier respectively) तकनीक विश Yयाँ /Technical Specifications Specification Document View File BOQ Detail Document View File Advisory-Please refer attached BOQ document for detailed consignee list and delivery period. परे षती/0रपो?टlग अिधकार तथा मा ा/Consignees/Reporting Officer and Quantity 9 / 15 H.सं./S.N o. परे षती/0रपो?टlग अिधकार /Consignee Reporting/Officer पता/Address मा ा /Quantity ?डलीवर के ?दन/Delivery Days 1 *********** ***********BHATINDA 1334 15 Wiper (Hमशः (ेणी 1 और (ेणी 2 के 'थानीय आपूित%कता% के jप म* अह%ता 5ाk करने के िलए आवPयक/Minimum 50% and 20% Local Content required for qualifying as Class 1 and Class 2 Local Supplier respectively) तकनीक विश Yयाँ /Technical Specifications Specification Document View File BOQ Detail Document View File Advisory-Please refer attached BOQ document for detailed consignee list and delivery period. परे षती/0रपो?टlग अिधकार तथा मा ा/Consignees/Reporting Officer and Quantity H.सं./S.N o. परे षती/0रपो?टlग अिधकार /Consignee Reporting/Officer पता/Address मा ा /Quantity ?डलीवर के ?दन/Delivery Days 1 *********** ***********BHATINDA 399 15 Duster Cloth (Hमशः (ेणी 1 और (ेणी 2 के 'थानीय आपूित%कता% के jप म* अह%ता 5ाk करने के िलए आवPयक/Minimum 50% and 20% Local Content required for qualifying as Class 1 and Class 2 Local Supplier respectively) तकनीक विश Yयाँ /Technical Specifications Specification Document View File BOQ Detail Document View File Advisory-Please refer attached BOQ document for detailed consignee list and delivery period. परे षती/0रपो?टlग अिधकार तथा मा ा/Consignees/Reporting Officer and Quantity 10 / 15 H.सं./S.N o. परे षती/0रपो?टlग अिधकार /Consignee Reporting/Officer पता/Address मा ा /Quantity ?डलीवर के ?दन/Delivery Days 1 *********** ***********BHATINDA 1058 15 Room Freshener (Hमशः (ेणी 1 और (ेणी 2 के 'थानीय आपूित%कता% के jप म* अह%ता 5ाk करने के िलए आवPयक/Minimum 50% and 20% Local Content required for"],
    ['What are the EMD requirement, ePBG percentage and duration, advisory bank, and payment timeline for Bid GEM/2026/B/8137664?', 'Sector Enterprises Headquarters, then this is to be determined and redressed by the concerned Buyer Organisation only. 8. Seeking experience from specific organization / department / institute only or from foreign / export experience. 9. Creating bid for items from incorrect categories. 10. Reference of conditions published on any external site or reference to external documents/clauses. 11. Asking for any Tender fee / Bid Participation fee, as the case may be. 12. Buyer added ATC Clauses which are in contravention of clauses defined in bid detail section, including specifications, EMD Detail, ePBG Detail and MII and MSE Purchase Preference sections of the bid, unless otherwise allowed by the applicable GeM GTC. 13. Any ATC clause in contravention with GeM GTC Clause 4 (xiii) (h) will be invalid. In case of multiple L1 bidders against a service bid, the buyer shall place the Contract by selection of a bidder amongst the L-1 bidders through a Random Algorithm executed by GeM system. 14. In a category based bid, adding additional items, through buyer added, additional scope of work/ additional terms and conditions/or any other document. If buyer needs more items along with the main item, the same must be added through bunching category based items or by bunching custom catalogues or bunching a BoQ with the main category based item, the same must not be done through ATC or Scope of Work. Further, if any seller has any objection/grievance against these additional clauses or otherwise on any aspect of this bid, they can raise their representation against the same by using the Representation window provided in the bid details field in Seller dashboard after logging in as a seller. Buyer is duty bound to reply to all such representations and would not be allowed to open bids if he fails to reply to such representations. All GeM Sellers/Service Providers shall ensure full compliance with all applicable labour laws, including the provisions, rules, schemes and guidelines under the four Labour Codes i.e. the Code on Wages, 2019; the Industrial Relations Code, 2020; the Occupational Safety, Health and Working Conditions Code, 2020; and the Code on Social Security, 2020 as and when notified and brought into force by the Government of India. For all provisions of the Labour Codes that are pending operationalisation through rules, schemes or notifications, the corresponding provisions of the pre-existing labour enactments (such as The Minimum Wages Act, 1948, The Payment of Wages Act, 1936, The Payment of Bonus Act, 1965, The Equal Remuneration Act, 1976, The Payment of Gratuity Act, 1972, etc. and relevant State Rules) shall continue to remain applicable. The Seller/ Service Providers shall, therefore, be responsible for ensuring compliance under: All notified and enforceable provisions of the new Labour Codes as mentioned hereinabove; and All operative provisions of the erstwhile Labour Laws until their complete substitution. All obligations relating to wages, social security, safety, working conditions, industrial relations etc. and any other statutory requirements shall be strictly met by the Seller/ Service Provider. Any non- compliance'],
    ['What type of projector and light source are specified, what is the delivery period, and what additional scope of work is required for the Multimedia Projector (MMP)?', 'upload a certificate from the OEM regarding the percentage of the local content and the details of locations at which the local value addition is made along with their bid, failing which no purchase preference shall be granted. In case the bid value is more than Rs 10 Crore, the declaration relating to percentage of local content shall be certified by the statutory auditor or cost auditor, if the OEM is a company and by a practicing cost accountant or a chartered accountant for OEMs other than companies as per the Public 4 / 10 Procurement (preference to Make-in -India) order 2017 dated 04.06.2020. Only Class-I and Class-II Local suppliers as per MII order dated 4.6.2020 will be eligible to bid. Non - Local suppliers as per MII order dated 04.06.2020 are not eligible to participate. However, eligible micro and small enterprises will be allowed to participate .The buyers are advised to refer the OM No.F.1/4/2021-PPD dated 18.05.2023. OM_No.1_4_2021_PPD_dated_18.05.2023 for compliance of Concurrent application of Public Procurement Policy for Micro and Small Enterprises Order, 2012 and Public Procurement (Preference to Make in India) Order, 2017 and its subsequent Orders/Notifications issued by concerned Ministry .Benefits of MSE will be allowed only if seller/service provider is validated on-line in GeM profile as well as validated and approved by Buyer after evaluation of documents submitted. 9. Purchase preference to Micro and Small Enterprises (MSEs): Purchase preference will be given to MSEs having valid Udyam Certificate and whose credentials are validated online through Udyam Registration portal as defined in Public Procurement Policy for Micro and Small Enterprises (MSEs) Order, 2012 dated 23.03.2012 issued by Ministry of Micro, Small and Medium Enterprises and its subsequent Orders/Notifications issued by concerned Ministry. If the bidder wants to avail themselves of the Purchase preference, the bidder must be the manufacturer / OEM of the offered product on GeM. In respect of bid for Services, the bidder must be the Service provider of the offered Service. Traders are excluded from the purview of Public Procurement Policy for Micro and Small Enterprises and hence resellers offering products manufactured by some other OEM are not eligible for any purchase preference. Relevant documentary evidence in this regard shall be uploaded along with the bid in respect of the offered product or service, and Buyer will decide eligibility for purchase preference based on documentary evidence submitted in case of product bids, whereas in case of services the eligibility is automatically validated. If L-1 is not an MSE and MSE Seller (s) has / have quoted price within L-1+ 15% (Selected by Buyer) of margin of purchase preference /price band defined in relevant policy, such MSE Seller shall be given opportunity to match L-1 price and contract will be awarded for 25% (selected by Buyer) percentage of total quantity. The buyers are advised to refer the OM_No.1_4_2021_PPD_dated_18.05.2023 for compliance of Concurrent application of Public Procurement Policy for Micro and Small Enterprises Order, 2012 and Public Procurement (Preference to Make in India) Order, 2017. Benefits'],
    ['Who is eligible to bid and participate in the Reverse Auction, and how should rates be quoted under the Buyer Added ATC clauses in Gem5?', 'participation. Also this is not going to be used as a criteria in determining reasonableness of quoted prices which would be determined by the buyer based on its own assessment of reasonableness and based on competitive prices received in Bid / RA process. 4. Short Duration Bid has been published by the Buyer with the approval of the Competent authority due to Emergency procurement of critical products/services. जीएसट क धारा 9(3)।/Section 9(3) Of GST Where ever RCM is applicable, sellers (Regular GST registered seller who opted out of FCM , unregistered seller, seller registered under composition scheme)will be forced to put Zero GST and GST cess in their bids. Buyer will have liability of paying the GST and GST cess to the government on the specified rate mentioned by them in this Bid. 5. Reverse Auction would be conducted amongst all the technically qualified bidders except the Highest quoting bidder. The technically qualified Highest Quoting bidder will not be allowed to participate in RA. However, H-1 will also be allowed to participate in RA in following cases: i. If number of technically qualified bidders are only 2 or 3. ii. If Buyer has chosen to split the bid amongst N sellers, and H1 bid is coming within N. iii. In case Primary product of only one OEM is left in contention for participation in RA on elimination of H-1. iv. If L-1 is non-MSE and H-1 is eligible MSE and H-1 price is coming within price band of 15% of Non-MSE L-1 v. If L-1 is non-MII and H-1 is eligible MII and H-1 price is coming within price band of 20% of Non-MII L-1 जीएसट क धारा 9(3)। / Section 9(3) Of GST Where ever RCM is applicable, sellers (Regular GST registered seller who opted out of FCM , unregistered seller, seller registered under composition scheme)will be forced to put Zero GST and GST cess in their bids. Buyer will have liability of paying the GST and GST cess to the government on the specified rate mentioned by them in this Bid. If the buyer has mentioned MSE purchase preference in ATC then service provider is required to upload necessary documents for MSE purchase preference for verification by the buyer during evaluation. अितTर^ योUयता /आवOयक डेटा/Additional Qualification/Data Required 3 / 7 Scope of Work:1796878392.pdf Competent Authority approval for additional SLA:1796878397.pdf Goods Transport Services - Per MT - Road Transportation Of Steel Materials From RINL Hyderabad Conversion To RINL Stockyard Kochi; Trailor; 40 Feet Long Steel Vehicle ( 6000 ) तकनीक विश Yयाँ /Technical Specifications ववरण/ Specification मूWय/ Values कोर / Core Nature of Goods Road Transportation of steel materials from RINL Hyderabad Conversion to RINL Stockyard Kochi Type of Truck trailor Size / Weight of vehicle 40 feet long steel vehicle Area of Operation Plains एडऑन /Addon(s) Loading NA Unloading NA Tracking System (GPS) NA Transit Insurance NA अितTर^ ववरण /Additional Details Start Location Zipcode 529207 Drop Location Zipcode 683106 ;ेता Hारा िनधा%Tरत 0यूनतम मूWय/Minimum Floor Price defined by'],
]
scores = model.predict(pairs)
print(scores)
# [ 1.1662 -6.9537 -6.2484 -8.508  -4.3576]

# Or rank different texts based on similarity to a single text
ranks = model.rank(
    'What are the contract period, minimum average annual turnover, past experience required, and payment timeline for Bid GEM/2026/B/8375866?',
    [
        "बड ववरण/Bid Details बड बंद होने क तार ख/समय /Bid End Date/Time 14-12-2026 11:00:00 बड खुलने क तार ख/समय /Bid Opening Date/Time 15-12-2026 11:00:00 बड पेशकश वैधता (बंद होने क तार ख से)/Bid Offer Validity (From End Date) 90 (Days) मं ालय/रा!य का नाम/Ministry/State Name Ministry Of Steel वभाग का नाम/Department Name Rashtriya Ispat Nigam Limited संगठन का नाम/Organisation Name Rashtriya Ispat Nigam Limited काया%लय का नाम/Office Name Visakhapatnam Steel Plant िशकायत िनवारण के संपक% ववरण/ Contact details of Grievance redressal HOD Email id :hodmm@vizagsteel.com Buyer Email id: battulajeevani20@vizagsteel.com व'तु (ेणी /Item Category Goods Transport Services - Per MT - Road Transportation of steel materials from RINL Hyderabad Conversion to RINL Stockyard Kochi; trailor; 40 feet long steel vehicle अनुबंध अविध /Contract Period 6 Month(s) पछले 3 व-ीय वष/ का बडर का 0यूनतम औसत वा ष%क व-ीय टन%ओवर/Minimum Average Annual Turnover of the bidder (For the last 3 Financial Years) 20 Lakh (s) उ0ह ं/समान सेवा के िलए अपे78त वगत अनुभव के वष%/Years of Past Experience Required for same/similar service 3 Year (s) टन%ओवर पा ता मानदंड/Turnover eligibility criteria To be verified by the buyer at the time of technical evaluation एमएसएमई के िलए अनुभव के वष/ और टन%ओवर से छूट :दान क गई है/MSE Relaxation for Years of Experience and Turnover No 'टाट%अप के िलए अनुभव के वष/ और टन%ओवर से छूट :दान क गई है /Startup Relaxation for Years of Experience and Turnover No व;ेता से मांगे गए द'तावेज़/Document required from seller Experience Criteria,Bidder Turnover,Certificate (Requested in ATC) *In case any bidder is seeking exemption from Experience / Turnover Criteria, the supporting documents to prove his eligibility for exemption must be uploaded for evaluation by the buyer बड सं=या/Bid Number: GEM/2026/B/8375866 >दनांक /Dated: 10-12-2026 बड द'तावेज़ / Bid Document 1 / 7 Eया आप िन वदाकारG Hारा अपलोड >कए गए द'तावेज़G को िन वदा मI भाग लेने वाले सभी िन वदाकारG को >दखाना चाहते हK? संदभ% मेनू है/Do you want to show documents uploaded by bidders to all bidders participated in bid? No बड लगाने क समय सीमा 'वतः नह ं बढ़ाने के िलए आवOयक बड क सं=या। / Minimum number of bids required to disable automatic bid extension 3 >दनG क सं=या, 7जनके िलए बड लगाने क समय-सीमा बढ़ाई जाएगी। / Number of days for which Bid would be auto-extended 3 ऑटो एEसटIशन अिधकतम >कतनी बार >कया जाना है। / Number of Auto Extension count 1 बड से Tरवस% नीलामी स>;य >कया/Bid to RA enabled Yes Tरवस% नीलामी योUयता िनयम/RA Qualiﬁcation Rule H1-Highest Priced Bid Elimination ;ेता के िलए उपलVध आईट सी/ITC available to buyer Yes लागू आरसीएम/RCM Applicable Yes बड का :कार/Type of Bid Two Packet Bid तकनीक मूWयांकन के दौरान तकनीक 'पYीकरण हेतु अनुमत समय /Time allowed for Technical Clarifications during technical evaluation 2 Days Payment Timelines Payments shall be made to the Seller within 15 days of issue of service delivery acceptance certificate (SDAC) and on-line submission of bills (This is in supersession of 10 days time as provided in clause 12 of GeM",
        "1 *********** ***********BHATINDA 2004 15 Acid (Hमशः (ेणी 1 और (ेणी 2 के 'थानीय आपूित%कता% के jप म* अह%ता 5ाk करने के िलए आवPयक/Minimum 50% and 20% Local Content required for qualifying as Class 1 and Class 2 Local Supplier respectively) तकनीक विश Yयाँ /Technical Specifications Specification Document View File BOQ Detail Document View File Advisory-Please refer attached BOQ document for detailed consignee list and delivery period. परे षती/0रपो?टlग अिधकार तथा मा ा/Consignees/Reporting Officer and Quantity 8 / 15 H.सं./S.N o. परे षती/0रपो?टlग अिधकार /Consignee Reporting/Officer पता/Address मा ा /Quantity ?डलीवर के ?दन/Delivery Days 1 *********** ***********BHATINDA 2004 15 Toilet Cleaning Brush (Hमशः (ेणी 1 और (ेणी 2 के 'थानीय आपूित%कता% के jप म* अह%ता 5ाk करने के िलए आवPयक/Minimum 50% and 20% Local Content required for qualifying as Class 1 and Class 2 Local Supplier respectively) तकनीक विश Yयाँ /Technical Specifications Specification Document View File BOQ Detail Document View File Advisory-Please refer attached BOQ document for detailed consignee list and delivery period. परे षती/0रपो?टlग अिधकार तथा मा ा/Consignees/Reporting Officer and Quantity H.सं./S.N o. परे षती/0रपो?टlग अिधकार /Consignee Reporting/Officer पता/Address मा ा /Quantity ?डलीवर के ?दन/Delivery Days 1 *********** ***********BHATINDA 2004 15 Mopper Pochha (Hमशः (ेणी 1 और (ेणी 2 के 'थानीय आपूित%कता% के jप म* अह%ता 5ाk करने के िलए आवPयक/Minimum 50% and 20% Local Content required for qualifying as Class 1 and Class 2 Local Supplier respectively) तकनीक विश Yयाँ /Technical Specifications Specification Document View File BOQ Detail Document View File Advisory-Please refer attached BOQ document for detailed consignee list and delivery period. परे षती/0रपो?टlग अिधकार तथा मा ा/Consignees/Reporting Officer and Quantity 9 / 15 H.सं./S.N o. परे षती/0रपो?टlग अिधकार /Consignee Reporting/Officer पता/Address मा ा /Quantity ?डलीवर के ?दन/Delivery Days 1 *********** ***********BHATINDA 1334 15 Wiper (Hमशः (ेणी 1 और (ेणी 2 के 'थानीय आपूित%कता% के jप म* अह%ता 5ाk करने के िलए आवPयक/Minimum 50% and 20% Local Content required for qualifying as Class 1 and Class 2 Local Supplier respectively) तकनीक विश Yयाँ /Technical Specifications Specification Document View File BOQ Detail Document View File Advisory-Please refer attached BOQ document for detailed consignee list and delivery period. परे षती/0रपो?टlग अिधकार तथा मा ा/Consignees/Reporting Officer and Quantity H.सं./S.N o. परे षती/0रपो?टlग अिधकार /Consignee Reporting/Officer पता/Address मा ा /Quantity ?डलीवर के ?दन/Delivery Days 1 *********** ***********BHATINDA 399 15 Duster Cloth (Hमशः (ेणी 1 और (ेणी 2 के 'थानीय आपूित%कता% के jप म* अह%ता 5ाk करने के िलए आवPयक/Minimum 50% and 20% Local Content required for qualifying as Class 1 and Class 2 Local Supplier respectively) तकनीक विश Yयाँ /Technical Specifications Specification Document View File BOQ Detail Document View File Advisory-Please refer attached BOQ document for detailed consignee list and delivery period. परे षती/0रपो?टlग अिधकार तथा मा ा/Consignees/Reporting Officer and Quantity 10 / 15 H.सं./S.N o. परे षती/0रपो?टlग अिधकार /Consignee Reporting/Officer पता/Address मा ा /Quantity ?डलीवर के ?दन/Delivery Days 1 *********** ***********BHATINDA 1058 15 Room Freshener (Hमशः (ेणी 1 और (ेणी 2 के 'थानीय आपूित%कता% के jप म* अह%ता 5ाk करने के िलए आवPयक/Minimum 50% and 20% Local Content required for",
        'Sector Enterprises Headquarters, then this is to be determined and redressed by the concerned Buyer Organisation only. 8. Seeking experience from specific organization / department / institute only or from foreign / export experience. 9. Creating bid for items from incorrect categories. 10. Reference of conditions published on any external site or reference to external documents/clauses. 11. Asking for any Tender fee / Bid Participation fee, as the case may be. 12. Buyer added ATC Clauses which are in contravention of clauses defined in bid detail section, including specifications, EMD Detail, ePBG Detail and MII and MSE Purchase Preference sections of the bid, unless otherwise allowed by the applicable GeM GTC. 13. Any ATC clause in contravention with GeM GTC Clause 4 (xiii) (h) will be invalid. In case of multiple L1 bidders against a service bid, the buyer shall place the Contract by selection of a bidder amongst the L-1 bidders through a Random Algorithm executed by GeM system. 14. In a category based bid, adding additional items, through buyer added, additional scope of work/ additional terms and conditions/or any other document. If buyer needs more items along with the main item, the same must be added through bunching category based items or by bunching custom catalogues or bunching a BoQ with the main category based item, the same must not be done through ATC or Scope of Work. Further, if any seller has any objection/grievance against these additional clauses or otherwise on any aspect of this bid, they can raise their representation against the same by using the Representation window provided in the bid details field in Seller dashboard after logging in as a seller. Buyer is duty bound to reply to all such representations and would not be allowed to open bids if he fails to reply to such representations. All GeM Sellers/Service Providers shall ensure full compliance with all applicable labour laws, including the provisions, rules, schemes and guidelines under the four Labour Codes i.e. the Code on Wages, 2019; the Industrial Relations Code, 2020; the Occupational Safety, Health and Working Conditions Code, 2020; and the Code on Social Security, 2020 as and when notified and brought into force by the Government of India. For all provisions of the Labour Codes that are pending operationalisation through rules, schemes or notifications, the corresponding provisions of the pre-existing labour enactments (such as The Minimum Wages Act, 1948, The Payment of Wages Act, 1936, The Payment of Bonus Act, 1965, The Equal Remuneration Act, 1976, The Payment of Gratuity Act, 1972, etc. and relevant State Rules) shall continue to remain applicable. The Seller/ Service Providers shall, therefore, be responsible for ensuring compliance under: All notified and enforceable provisions of the new Labour Codes as mentioned hereinabove; and All operative provisions of the erstwhile Labour Laws until their complete substitution. All obligations relating to wages, social security, safety, working conditions, industrial relations etc. and any other statutory requirements shall be strictly met by the Seller/ Service Provider. Any non- compliance',
        'upload a certificate from the OEM regarding the percentage of the local content and the details of locations at which the local value addition is made along with their bid, failing which no purchase preference shall be granted. In case the bid value is more than Rs 10 Crore, the declaration relating to percentage of local content shall be certified by the statutory auditor or cost auditor, if the OEM is a company and by a practicing cost accountant or a chartered accountant for OEMs other than companies as per the Public 4 / 10 Procurement (preference to Make-in -India) order 2017 dated 04.06.2020. Only Class-I and Class-II Local suppliers as per MII order dated 4.6.2020 will be eligible to bid. Non - Local suppliers as per MII order dated 04.06.2020 are not eligible to participate. However, eligible micro and small enterprises will be allowed to participate .The buyers are advised to refer the OM No.F.1/4/2021-PPD dated 18.05.2023. OM_No.1_4_2021_PPD_dated_18.05.2023 for compliance of Concurrent application of Public Procurement Policy for Micro and Small Enterprises Order, 2012 and Public Procurement (Preference to Make in India) Order, 2017 and its subsequent Orders/Notifications issued by concerned Ministry .Benefits of MSE will be allowed only if seller/service provider is validated on-line in GeM profile as well as validated and approved by Buyer after evaluation of documents submitted. 9. Purchase preference to Micro and Small Enterprises (MSEs): Purchase preference will be given to MSEs having valid Udyam Certificate and whose credentials are validated online through Udyam Registration portal as defined in Public Procurement Policy for Micro and Small Enterprises (MSEs) Order, 2012 dated 23.03.2012 issued by Ministry of Micro, Small and Medium Enterprises and its subsequent Orders/Notifications issued by concerned Ministry. If the bidder wants to avail themselves of the Purchase preference, the bidder must be the manufacturer / OEM of the offered product on GeM. In respect of bid for Services, the bidder must be the Service provider of the offered Service. Traders are excluded from the purview of Public Procurement Policy for Micro and Small Enterprises and hence resellers offering products manufactured by some other OEM are not eligible for any purchase preference. Relevant documentary evidence in this regard shall be uploaded along with the bid in respect of the offered product or service, and Buyer will decide eligibility for purchase preference based on documentary evidence submitted in case of product bids, whereas in case of services the eligibility is automatically validated. If L-1 is not an MSE and MSE Seller (s) has / have quoted price within L-1+ 15% (Selected by Buyer) of margin of purchase preference /price band defined in relevant policy, such MSE Seller shall be given opportunity to match L-1 price and contract will be awarded for 25% (selected by Buyer) percentage of total quantity. The buyers are advised to refer the OM_No.1_4_2021_PPD_dated_18.05.2023 for compliance of Concurrent application of Public Procurement Policy for Micro and Small Enterprises Order, 2012 and Public Procurement (Preference to Make in India) Order, 2017. Benefits',
        'participation. Also this is not going to be used as a criteria in determining reasonableness of quoted prices which would be determined by the buyer based on its own assessment of reasonableness and based on competitive prices received in Bid / RA process. 4. Short Duration Bid has been published by the Buyer with the approval of the Competent authority due to Emergency procurement of critical products/services. जीएसट क धारा 9(3)।/Section 9(3) Of GST Where ever RCM is applicable, sellers (Regular GST registered seller who opted out of FCM , unregistered seller, seller registered under composition scheme)will be forced to put Zero GST and GST cess in their bids. Buyer will have liability of paying the GST and GST cess to the government on the specified rate mentioned by them in this Bid. 5. Reverse Auction would be conducted amongst all the technically qualified bidders except the Highest quoting bidder. The technically qualified Highest Quoting bidder will not be allowed to participate in RA. However, H-1 will also be allowed to participate in RA in following cases: i. If number of technically qualified bidders are only 2 or 3. ii. If Buyer has chosen to split the bid amongst N sellers, and H1 bid is coming within N. iii. In case Primary product of only one OEM is left in contention for participation in RA on elimination of H-1. iv. If L-1 is non-MSE and H-1 is eligible MSE and H-1 price is coming within price band of 15% of Non-MSE L-1 v. If L-1 is non-MII and H-1 is eligible MII and H-1 price is coming within price band of 20% of Non-MII L-1 जीएसट क धारा 9(3)। / Section 9(3) Of GST Where ever RCM is applicable, sellers (Regular GST registered seller who opted out of FCM , unregistered seller, seller registered under composition scheme)will be forced to put Zero GST and GST cess in their bids. Buyer will have liability of paying the GST and GST cess to the government on the specified rate mentioned by them in this Bid. If the buyer has mentioned MSE purchase preference in ATC then service provider is required to upload necessary documents for MSE purchase preference for verification by the buyer during evaluation. अितTर^ योUयता /आवOयक डेटा/Additional Qualification/Data Required 3 / 7 Scope of Work:1796878392.pdf Competent Authority approval for additional SLA:1796878397.pdf Goods Transport Services - Per MT - Road Transportation Of Steel Materials From RINL Hyderabad Conversion To RINL Stockyard Kochi; Trailor; 40 Feet Long Steel Vehicle ( 6000 ) तकनीक विश Yयाँ /Technical Specifications ववरण/ Specification मूWय/ Values कोर / Core Nature of Goods Road Transportation of steel materials from RINL Hyderabad Conversion to RINL Stockyard Kochi Type of Truck trailor Size / Weight of vehicle 40 feet long steel vehicle Area of Operation Plains एडऑन /Addon(s) Loading NA Unloading NA Tracking System (GPS) NA Transit Insurance NA अितTर^ ववरण /Additional Details Start Location Zipcode 529207 Drop Location Zipcode 683106 ;ेता Hारा िनधा%Tरत 0यूनतम मूWय/Minimum Floor Price defined by',
    ]
)
# [{'corpus_id': ..., 'score': ...}, {'corpus_id': ..., 'score': ...}, ...]
```

<!--
### Downstream Usage (Sentence Transformers)

You can finetune this model on your own dataset.

<details><summary>Click to expand</summary>

</details>
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Dataset

#### Unnamed Dataset

* Size: 441 training samples
* Columns: <code>sentence_0</code>, <code>sentence_1</code>, and <code>label</code>
* Approximate statistics based on the first 100 samples:
  |          | sentence_0                                                                         | sentence_1                                                                           | label                                                          |
  |:---------|:-----------------------------------------------------------------------------------|:-------------------------------------------------------------------------------------|:---------------------------------------------------------------|
  | type     | string                                                                             | string                                                                               | float                                                          |
  | modality | text                                                                               | text                                                                                 |                                                                |
  | details  | <ul><li>min: 18 tokens</li><li>mean: 30.85 tokens</li><li>max: 45 tokens</li></ul> | <ul><li>min: 117 tokens</li><li>mean: 508.2 tokens</li><li>max: 512 tokens</li></ul> | <ul><li>min: 0.0</li><li>mean: 0.05</li><li>max: 1.0</li></ul> |
* Samples:
  | sentence_0                                                                                                                                                   | sentence_1                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               | label            |
  |:-------------------------------------------------------------------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:-----------------|
  | <code>What are the contract period, minimum average annual turnover, past experience required, and payment timeline for Bid GEM/2026/B/8375866?</code>       | <code>बड ववरण/Bid Details बड बंद होने क तार ख/समय /Bid End Date/Time 14-12-2026 11:00:00 बड खुलने क तार ख/समय /Bid Opening Date/Time 15-12-2026 11:00:00 बड पेशकश वैधता (बंद होने क तार ख से)/Bid Offer Validity (From End Date) 90 (Days) मं ालय/रा!य का नाम/Ministry/State Name Ministry Of Steel वभाग का नाम/Department Name Rashtriya Ispat Nigam Limited संगठन का नाम/Organisation Name Rashtriya Ispat Nigam Limited काया%लय का नाम/Office Name Visakhapatnam Steel Plant िशकायत िनवारण के संपक% ववरण/ Contact details of Grievance redressal HOD Email id :hodmm@vizagsteel.com Buyer Email id: battulajeevani20@vizagsteel.com व'तु (ेणी /Item Category Goods Transport Services - Per MT - Road Transportation of steel materials from RINL Hyderabad Conversion to RINL Stockyard Kochi; trailor; 40 feet long steel vehicle अनुबंध अविध /Contract Period 6 Month(s) पछले 3 व-ीय वष/ का बडर का 0यूनतम औसत वा ष%क व-ीय टन%ओवर/Minimum Average Annual Turnover of the bidder (For the last 3 Financial Years) 20 Lakh (s) उ0ह ं/समान स...</code> | <code>1.0</code> |
  | <code>What is the route, vehicle type and size, total quantity in MT, and GST Reverse Charge Mechanism (RCM) rate for the RINL transportation tender?</code> | <code>1 *********** ***********BHATINDA 2004 15 Acid (Hमशः (ेणी 1 और (ेणी 2 के 'थानीय आपूित%कता% के jप म* अह%ता 5ाk करने के िलए आवPयक/Minimum 50% and 20% Local Content required for qualifying as Class 1 and Class 2 Local Supplier respectively) तकनीक विश Yयाँ /Technical Specifications Specification Document View File BOQ Detail Document View File Advisory-Please refer attached BOQ document for detailed consignee list and delivery period. परे षती/0रपो?टlग अिधकार तथा मा ा/Consignees/Reporting Officer and Quantity 8 / 15 H.सं./S.N o. परे षती/0रपो?टlग अिधकार /Consignee Reporting/Officer पता/Address मा ा /Quantity ?डलीवर के ?दन/Delivery Days 1 *********** ***********BHATINDA 2004 15 Toilet Cleaning Brush (Hमशः (ेणी 1 और (ेणी 2 के 'थानीय आपूित%कता% के jप म* अह%ता 5ाk करने के िलए आवPयक/Minimum 50% and 20% Local Content required for qualifying as Class 1 and Class 2 Local Supplier respectively) तकनीक विश Yयाँ /Technical Specifications Specification Document View File BOQ Detail Document View File Adv...</code> | <code>0.0</code> |
  | <code>What are the EMD requirement, ePBG percentage and duration, advisory bank, and payment timeline for Bid GEM/2026/B/8137664?</code>                     | <code>Sector Enterprises Headquarters, then this is to be determined and redressed by the concerned Buyer Organisation only. 8. Seeking experience from specific organization / department / institute only or from foreign / export experience. 9. Creating bid for items from incorrect categories. 10. Reference of conditions published on any external site or reference to external documents/clauses. 11. Asking for any Tender fee / Bid Participation fee, as the case may be. 12. Buyer added ATC Clauses which are in contravention of clauses defined in bid detail section, including specifications, EMD Detail, ePBG Detail and MII and MSE Purchase Preference sections of the bid, unless otherwise allowed by the applicable GeM GTC. 13. Any ATC clause in contravention with GeM GTC Clause 4 (xiii) (h) will be invalid. In case of multiple L1 bidders against a service bid, the buyer shall place the Contract by selection of a bidder amongst the L-1 bidders through a Random Algorithm executed by GeM system. 14....</code> | <code>0.0</code> |
* Loss: [<code>BinaryCrossEntropyLoss</code>](https://sbert.net/docs/package_reference/cross_encoder/losses.html#binarycrossentropyloss) with these parameters:
  ```json
  {
      "activation_fn": "torch.nn.modules.linear.Identity",
      "pos_weight": null
  }
  ```

### Training Hyperparameters

#### All Hyperparameters
<details><summary>Click to expand</summary>

- `per_device_train_batch_size`: 8
- `num_train_epochs`: 3
- `max_steps`: -1
- `learning_rate`: 5e-05
- `lr_scheduler_type`: linear
- `lr_scheduler_kwargs`: None
- `warmup_steps`: 0
- `optim`: adamw_torch_fused
- `optim_args`: None
- `weight_decay`: 0.0
- `adam_beta1`: 0.9
- `adam_beta2`: 0.999
- `adam_epsilon`: 1e-08
- `optim_target_modules`: None
- `gradient_accumulation_steps`: 1
- `average_tokens_across_devices`: True
- `max_grad_norm`: 1
- `label_smoothing_factor`: 0.0
- `bf16`: False
- `fp16`: False
- `bf16_full_eval`: False
- `fp16_full_eval`: False
- `tf32`: None
- `activation_checkpointing`: False
- `activation_checkpointing_kwargs`: None
- `gradient_checkpointing`: False
- `gradient_checkpointing_kwargs`: None
- `torch_compile`: False
- `torch_compile_backend`: None
- `torch_compile_mode`: None
- `use_liger_kernel`: False
- `liger_kernel_config`: None
- `use_cache`: False
- `neftune_noise_alpha`: None
- `torch_empty_cache_steps`: None
- `auto_find_batch_size`: False
- `log_on_each_node`: True
- `logging_nan_inf_filter`: True
- `include_num_input_tokens_seen`: no
- `log_level`: passive
- `log_level_replica`: warning
- `disable_tqdm`: False
- `project`: huggingface
- `trackio_space_id`: None
- `trackio_bucket_id`: None
- `trackio_static_space_id`: None
- `per_device_eval_batch_size`: 8
- `prediction_loss_only`: True
- `eval_on_start`: False
- `eval_do_concat_batches`: True
- `eval_use_gather_object`: False
- `eval_accumulation_steps`: None
- `include_for_metrics`: []
- `batch_eval_metrics`: False
- `save_only_model`: False
- `save_on_each_node`: False
- `enable_jit_checkpoint`: False
- `push_to_hub`: False
- `hub_private_repo`: None
- `hub_model_id`: None
- `hub_strategy`: every_save
- `hub_always_push`: False
- `hub_revision`: None
- `load_best_model_at_end`: False
- `ignore_data_skip`: False
- `restore_callback_states_from_checkpoint`: False
- `full_determinism`: False
- `seed`: 42
- `data_seed`: None
- `use_cpu`: False
- `accelerator_config`: {'split_batches': False, 'dispatch_batches': None, 'even_batches': True, 'use_seedable_sampler': True, 'non_blocking': False, 'gradient_accumulation_kwargs': None}
- `parallelism_config`: None
- `dataloader_drop_last`: False
- `dataloader_num_workers`: 0
- `dataloader_pin_memory`: True
- `dataloader_persistent_workers`: False
- `dataloader_prefetch_factor`: None
- `dataloader_multiprocessing_context`: None
- `dataloader_in_order`: True
- `remove_unused_columns`: True
- `label_names`: None
- `train_sampling_strategy`: random
- `length_column_name`: length
- `ddp_find_unused_parameters`: None
- `ddp_bucket_cap_mb`: None
- `ddp_broadcast_buffers`: False
- `ddp_static_graph`: None
- `ddp_backend`: None
- `ddp_timeout`: 1800
- `fsdp`: None
- `fsdp_config`: None
- `deepspeed`: None
- `debug`: []
- `skip_memory_metrics`: True
- `do_predict`: False
- `resume_from_checkpoint`: None
- `local_rank`: -1
- `prompts`: None
- `batch_sampler`: batch_sampler
- `multi_dataset_batch_sampler`: proportional
- `router_mapping`: {}
- `learning_rate_mapping`: {}
- `warmup_ratio`: None

</details>

### Training Time
- **Training**: 29.9 seconds

### Framework Versions
- Python: 3.13.7
- Sentence Transformers: 6.3.0
- Transformers: 5.27.1
- PyTorch: 2.11.0+cu130
- Accelerate: 1.16.0
- Datasets: 5.2.0
- Tokenizers: 0.23.3

## Additional Resources

- [Training and Finetuning Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-reranker): the end-to-end guide for training or finetuning Cross Encoder (reranker) models.
- [Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/multimodal-sentence-transformers): use text, image, audio, and video reranker models through the same API.
- [Training and Finetuning Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-multimodal-sentence-transformers): training multimodal Cross Encoders.

## Citation

### BibTeX

#### Sentence Transformers
```bibtex
@inproceedings{reimers-2019-sentence-bert,
    title = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    author = "Reimers, Nils and Gurevych, Iryna",
    booktitle = "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing",
    month = "11",
    year = "2019",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/1908.10084",
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->