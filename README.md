Semantic Search Engine for NaijaSwift Logistics

A small-scale semantic search engine built for NaijaSwift Logistics, a Nigerian dispatch and interstate delivery company. This project compares custom-trained Word2Vec + ChromaDB semantic search against traditional keyword overlap search using realistic Nigerian logistics queries.

Project Overview

Traditional keyword search fails when customers use everyday Nigerian phrasing (such as "bike man", "fuel", or "ikeja office") that does not match formal FAQ terminology (such as "dispatch riders", "flammable liquids", or "ikeja yaba or lekki hubs"). To solve this, a custom Word2Vec model is trained on both formal FAQs and everyday background sentences to learn contextual word associations, then indexed into ChromaDB using cosine distance.

Task 1: Dataset


10 Logistics FAQs (Indexed in ChromaDB)

1. faq1 (delivery): same day dispatch riders operate within lagos mainland and island for bookings made before 2pm
2. faq2 (delivery): interstate cargo to abuja port harcourt and ibadan arrives within 2 to 4 working days
3. faq3 (pricing): shipping fees are calculated using parcel weight and total distance covered
4. faq4 (pricing): express air freight incurs an extra surcharge compared to standard road haulage
5. faq5 (tracking): customers enter their waybill tracking code online on our website or whatsapp bot for live gps updates to see where their package has reached
6. faq6 (safety): we do not transport flammable liquids illegal substances perishable raw meat or live animals
7. faq7 (safety): goods in transit insurance covers verified damage up to 200000 naira
8. faq8 (pickup): our dispatch rider will wait 15 minutes free at pickup before demurrage charges apply
9. faq9 (pickup): customers can drop off prepackaged boxes at our ikeja yaba or lekki hubs
10. faq10 (payment): pay via instant bank transfer pos terminal on pickup or corporate wallet

8 Background Sentences (Training Context Only)

Used solely during Word2Vec training to bridge everyday customer vocabulary with formal FAQ terms:
• a dispatch bike rider delivers small packages and parcels across lagos mainland and island the same day
• sending interstate cargo and heavy bags from lagos to abuja or port harcourt takes a few working days to arrive
• delivery cost and shipping fees depend on the weight of your carton and the distance to the destination
• customers check their waybill tracking code online to see where their rider and package have reached
• banned dangerous items like fuel chemicals perishable food and animals cannot go inside our delivery vans
• transit insurance protects fragile goods and pays compensation if a parcel gets damaged on the road
• you can bring your packed box to our office drop off hubs in ikeja yaba or lekki instead of home pickup
• senders and receivers can pay delivery charges easily using bank transfer card pos or wallet balance

Task 2: How the Search Engine Works

1. Preprocessing: All FAQs and background sentences are lowercased, stripped of punctuation, and filtered using a custom stopword list.
2. Word2Vec Training: A gensim Word2Vec model is trained on all 18 sentences (10 FAQs + 8 background sentences) so everyday words co-occur with formal domain vocabulary.
3. Sentence Embeddings: Each FAQ is converted into a single dense vector by averaging the Word2Vec embeddings of its non-stopword tokens.
4. Vector Storage: Only the 10 FAQs are stored in a ChromaDB collection configured with hnsw:space = "cosine".

Task 3: Evaluation & Comparison


Question	Expected FAQ	Semantic top result	Keyword top result	Which did better?
are fuel chemicals and food banned inside your vans
	we do not transport flammable liquids illegal substances perishable raw meat or live animals	we do not transport flammable liquids illegal substances perishable raw meat or live animals	same day dispatch riders operate within lagos mainland and island for bookings made before 2pm	Semantic search
how do i check my tracking code online to see where my package has reached
	customers enter their waybill tracking code online on our website or whatsapp bot for live gps updates to see where their package has reached	customers enter their waybill tracking code online on our website or whatsapp bot for live gps updates to see where their package has reached	customers enter their waybill tracking code online on our website or whatsapp bot for live gps updates to see where their package has reached	Both
how much will delivery cost for a heavy carton based on weight
	shipping fees are calculated using parcel weight and total distance covered	shipping fees are calculated using parcel weight and total distance covered	shipping fees are calculated using parcel weight and total distance covered	Both
can i bring my box to your ikeja office instead of waiting
	customers can drop off prepackaged boxes at our ikeja yaba or lekki hubs	customers can drop off prepackaged boxes at our ikeja yaba or lekki hubs	customers can drop off prepackaged boxes at our ikeja yaba or lekki hubs	Both

Task 3: Evaluation & ComparisonExport to Sheets

Task 4: Reflection

Semantic search clearly outperformed keyword search on the first question ("are fuel chemicals and food banned inside your vans"), successfully matching the safety FAQ even though there were zero overlapping keywords, whereas keyword search returned an unrelated delivery FAQ. On the remaining three questions, both methods identified the correct top result because they shared key terms like "weight", "ikeja", or exact phrasing from the tracking sentence. However, semantic search still struggled on the banned-items query by producing a relatively high distance score (0.272) that triggered the fallback message instead of confidently answering, because training Word2Vec from scratch on only 18 sentences provided limited context to pull "fuel", "chemicals", and "food" closer to "flammable liquids" and "perishable raw meat". To improve it, I would expand the background corpus with more varied training sentences, adjust the confidence threshold slightly, or replace the custom Word2Vec model with a pretrained sentence embedding model.

Bonus: Confidence Threshold Fallback

When the top ChromaDB match exceeds the cosine distance threshold, the system prints "I'm not sure, please contact support" rather than returning a low-confidence guess. The distance cutoff was chosen by comparing the cosine distances of valid in-domain matches (0.058–0.064 for strong matches, 0.272 for indirect synonym matches) against unrelated matches (0.41–0.56), setting the threshold between those two clusters to prevent false positives on out-of-scope customer questions.

Setup & Usage

1. Install dependencies:bash
pip install gensim chromadb numpy
Use code with caution.
2. Open the Jupyter Notebook (semantic_search_logistics.ipynb) and run all cells top to bottom to train the Word2Vec embeddings, populate the ChromaDB collection, and run the side-by-side search evaluation.
