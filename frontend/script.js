document.getElementById('prediction-form').addEventListener('submit', async (e) => {
    e.preventDefault(); // Stop page from reloading

    // 1. Show loading state
    document.getElementById('loading').classList.remove('hidden');
    document.getElementById('result-content').classList.add('hidden');
    
    const submitBtn = document.getElementById('submit-btn');
    submitBtn.disabled = true;

    // 2. Gather data from the form
    const passengerData = {
        Pclass: parseInt(document.getElementById('Pclass').value),
        Sex: parseInt(document.getElementById('Sex').value),
        Age: parseFloat(document.getElementById('Age').value),
        SibSp: parseInt(document.getElementById('SibSp').value),
        Parch: parseInt(document.getElementById('Parch').value),
        Fare: parseFloat(document.getElementById('Fare').value),
        Embarked: parseInt(document.getElementById('Embarked').value)
    };

    try {
        // 3. Send data to the FastAPI backend
        const response = await fetch('http://127.0.0.1:8000/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(passengerData)
        });

        if (!response.ok) throw new Error('API request failed');

        const data = await response.json();

        // 4. Update the UI with the prediction
        const statusBadge = document.getElementById('survival-status');
        if (data.survived) {
            statusBadge.textContent = "SURVIVED";
            statusBadge.className = "status-badge survived";
        } else {
            statusBadge.textContent = "PERISHED";
            statusBadge.className = "status-badge perished";
        }

        document.getElementById('prob-survived').textContent = `${(data.confidence_scores.survived * 100).toFixed(0)}%`;
        document.getElementById('prob-perished').textContent = `${(data.confidence_scores.perished * 100).toFixed(0)}%`;
        
        document.getElementById('exp-pos').textContent = data.explanation.top_positive_feature;
        document.getElementById('exp-neg').textContent = data.explanation.top_negative_feature;

        // Reveal results
        document.getElementById('loading').classList.add('hidden');
        document.getElementById('result-content').classList.remove('hidden');

    } catch (error) {
        console.error("Error calling API:", error);
        alert("Make sure your Python backend is running on port 8000!");
        document.getElementById('loading').classList.add('hidden');
    } finally {
        submitBtn.disabled = false;
    }
});