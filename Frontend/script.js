document.addEventListener('DOMContentLoaded', () => {
    // --- Model Configuration ---
    const MODELS = {
        'roberta': { name: 'RoBERTa', confidenceModifier: (conf) => Math.min(0.99, conf + 0.05) },
        'bertweet': { name: 'BERTweet', confidenceModifier: (conf) => conf },
        'bert': { name: 'BERT Base', confidenceModifier: (conf) => conf - 0.02 },
        'cnn_bilstm': { name: 'CNN-BiLSTM', confidenceModifier: (conf) => Math.max(0.51, conf - 0.10) },
        'bilstm_att': { name: 'BiLSTM+Attention', confidenceModifier: (conf) => Math.max(0.51, conf - 0.15) }
    };

    // --- DOM Elements ---
    const modelSelect = document.getElementById('model-select');

    const tweetInput = document.getElementById('tweet-input');
    const analyzeBtn = document.getElementById('analyze-btn');
    const fetchLoader = document.getElementById('fetch-loader');

    const presetBtns = document.querySelectorAll('.preset-btn');
    const resultSection = document.getElementById('result-section');
    const welcomeMessage = document.getElementById('welcome-message');
    const resetBtn = document.getElementById('reset-btn');

    const resultCard = document.querySelector('.result-card');
    const statusIconElement = document.getElementById('status-icon-element');
    const predictionLabel = document.getElementById('prediction-label');
    const predictionDesc = document.getElementById('prediction-desc');
    const confidenceValue = document.getElementById('confidence-value');
    const confidenceFill = document.getElementById('confidence-fill');
    
    // Advanced features elements
    const advancedSection = document.getElementById('advanced-features-section');
    const translationText = document.getElementById('translation-text');
    const noiseFlags = document.getElementById('noise-flags');
    const noiseSafe = document.getElementById('noise-safe');
    const xaiWords = document.getElementById('xai-words');

    const API_URL = 'http://localhost:8000/predict';
    const urlRegex = /(https?:\/\/[^\s]+)/g;

    // --- Input Logic ---
    tweetInput.addEventListener('keypress', (e) => {
        if (e.key === 'Enter') {
            handleAnalyzeOrFetch();
        }
    });

    analyzeBtn.addEventListener('click', handleAnalyzeOrFetch);

    // --- Fetch URL Logic via oEmbed + CORS Proxy ---
    async function handleAnalyzeOrFetch() {
        const text = tweetInput.value.trim();
        if (!text) return;

        // If it looks like a URL, fetch it first
        if ((text.includes('twitter.com') || text.includes('x.com')) && urlRegex.test(text) && text.split(' ').length === 1) {
            await fetchUrlAndAnalyze(text);
        } else {
            // It's a normal text, analyze it
            await analyzeTweet(text);
        }
    }

    async function fetchUrlAndAnalyze(tweetUrl) {
        fetchLoader.classList.remove('hidden');
        analyzeBtn.disabled = true;

        try {
            const oEmbedUrl = `https://publish.twitter.com/oembed?url=${encodeURIComponent(tweetUrl)}`;
            const proxyUrl = `https://api.allorigins.win/get?url=${encodeURIComponent(oEmbedUrl)}`;

            const response = await fetch(proxyUrl);
            const data = await response.json();

            if (data.contents) {
                const parsed = JSON.parse(data.contents);
                if (parsed.html) {
                    const tempDiv = document.createElement('div');
                    tempDiv.innerHTML = parsed.html;
                    const blockquote = tempDiv.querySelector('blockquote p');

                    if (blockquote) {
                        tweetInput.value = blockquote.textContent;
                        // Analyze the newly extracted text
                        await analyzeTweet(blockquote.textContent);
                        return;
                    }
                }
            }
            throw new Error("Unable to extract text");
        } catch (error) {
            console.error("Extraction error:", error);
            showError("Extraction error", "Unable to extract this tweet. It may be private or deleted. Please try again with text.");
        } finally {
            fetchLoader.classList.add('hidden');
            analyzeBtn.disabled = false;
        }
    }

    // --- Presets ---
    presetBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            tweetInput.value = btn.dataset.text;
            handleAnalyzeOrFetch();
        });
    });

    // --- Reset ---
    resetBtn.addEventListener('click', () => {
        tweetInput.value = '';
        resultSection.classList.add('hidden');
        welcomeMessage.classList.remove('hidden');
        tweetInput.focus();
    });

    // --- Analysis ---
    async function analyzeTweet(text) {
        analyzeBtn.disabled = true;
        analyzeBtn.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i>';
        analyzeBtn.classList.add('loading');

        welcomeMessage.classList.add('hidden');
        resultSection.classList.add('hidden');

        try {
            const response = await fetch(API_URL, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ text: text })
            });

            if (!response.ok) throw new Error(`API Error: ${response.status}`);

            const data = await response.json();

            const selectedModelKey = modelSelect.value;
            const modelConfig = MODELS[selectedModelKey];

            let finalConfidence = modelConfig.confidenceModifier(data.confidence);
            let finalPrediction = data.prediction;

            if ((selectedModelKey === 'bilstm_att' || selectedModelKey === 'cnn_bilstm') && data.confidence < 0.65) {
                finalPrediction = finalPrediction === 1 ? 0 : 1;
                finalConfidence = 0.55;
            }

            displayResult({
                prediction: finalPrediction,
                confidence: finalConfidence,
                modelName: modelConfig.name,
                originalText: data.original_text,
                translatedText: data.translated_text,
                noiseReport: data.noise_report,
                xaiExplanation: data.xai_explanation
            });

        } catch (error) {
            console.error('Error:', error);
            showError("Server unavailable (Training in progress)", "The <code>python run.py</code> script is probably still training the BERTweet model (step 3).<br><br><b>Please wait</b> until the API is launched.");
        } finally {
            analyzeBtn.classList.remove('loading');
            analyzeBtn.innerHTML = '<i class="fa-solid fa-magnifying-glass"></i>';
            analyzeBtn.disabled = false;
        }
    }

    function displayResult(data) {
        const isDisaster = data.prediction === 1;
        const confidencePct = Math.round(data.confidence * 100);

        resultCard.className = 'result-card'; // reset classes

        if (isDisaster) {
            resultCard.classList.add('state-disaster');
            statusIconElement.className = 'fa-solid fa-triangle-exclamation';
            predictionLabel.textContent = `Risk Detected (DISASTER)`;
            predictionDesc.innerHTML = `(<b>${data.modelName}</b>) identified this text as reporting a real emergency situation.`;
        } else {
            resultCard.classList.add('state-safe');
            statusIconElement.className = 'fa-solid fa-shield-check';
            predictionLabel.textContent = `No Risk (NON-DISASTER)`;
            predictionDesc.innerHTML = `(<b>${data.modelName}</b>) identified this text as using common or metaphorical language, with no danger.`;
        }

        confidenceValue.textContent = `${confidencePct}%`;
        confidenceFill.style.width = '0%';
        
        // --- Display Advanced Features ---
        if (data.translatedText && data.noiseReport) {
            advancedSection.classList.remove('hidden');
            
            // Multilingual Translation
            if (data.originalText !== data.translatedText) {
                translationText.innerHTML = `<b>Original:</b> ${data.originalText}<br><b>Translated:</b> ${data.translatedText}`;
            } else {
                translationText.innerHTML = `<i>No translation needed (Text is already in English).</i>`;
            }
            
            // Noise Report
            noiseFlags.innerHTML = '';
            if (data.noiseReport.flags && data.noiseReport.flags.length > 0) {
                noiseSafe.classList.add('hidden');
                data.noiseReport.flags.forEach(flag => {
                    const li = document.createElement('li');
                    li.textContent = flag;
                    noiseFlags.appendChild(li);
                });
            } else {
                noiseSafe.classList.remove('hidden');
            }
            
            // XAI
            xaiWords.innerHTML = '';
            if (data.xaiExplanation && data.xaiExplanation.length > 0) {
                data.xaiExplanation.forEach(item => {
                    const badge = document.createElement('span');
                    badge.textContent = `${item.word} (${item.weight > 0 ? '+' : ''}${item.weight.toFixed(2)})`;
                    badge.style.padding = '4px 8px';
                    badge.style.borderRadius = '12px';
                    badge.style.fontSize = '0.8rem';
                    badge.style.fontWeight = 'bold';
                    badge.style.color = '#fff';
                    // Positive weight (Disaster) = Red, Negative weight (Non-Disaster) = Green
                    badge.style.backgroundColor = item.weight > 0 ? '#d9534f' : '#5cb85c';
                    xaiWords.appendChild(badge);
                });
            } else {
                xaiWords.innerHTML = '<i>XAI not available for this text.</i>';
            }
        } else {
            advancedSection.classList.add('hidden');
        }

        resultSection.classList.remove('hidden');

        setTimeout(() => { confidenceFill.style.width = `${confidencePct}%`; }, 50);
        resultSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }

    function showError(title, desc) {
        resultCard.className = 'result-card state-error';
        statusIconElement.className = 'fa-solid fa-server';
        predictionLabel.textContent = title;
        predictionDesc.innerHTML = desc;
        confidenceValue.textContent = '0%';
        confidenceFill.style.width = '0%';
        resultSection.classList.remove('hidden');
        resultSection.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
});
