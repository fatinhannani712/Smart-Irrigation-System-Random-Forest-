document.getElementById("predictionForm").addEventListener("submit", async function (event) {
    event.preventDefault();

    // Collect input values
    const N = parseFloat(document.getElementById("N").value);
    const P = parseFloat(document.getElementById("P").value);
    const K = parseFloat(document.getElementById("K").value);
    const temperature = parseFloat(document.getElementById("temperature").value);
    const humidity = parseFloat(document.getElementById("humidity").value);
    const ph = parseFloat(document.getElementById("ph").value);
    const rainfall = parseFloat(document.getElementById("rainfall").value);
    const soil_moisture = parseFloat(document.getElementById("soil_moisture").value);
    const soil_type = parseInt(document.getElementById("soil_type").value);

    // Prepare the input data array
    const inputData = [N, P, K, temperature, humidity, ph, rainfall, soil_moisture, soil_type];

    // Send the input data to the backend for prediction (mocking a call for now)
    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ input_data: inputData })
        });
        
        const result = await response.json();
        
        // Display the results
        document.getElementById("waterResult").innerText = `Water Needed: ${result.water_needed}`;
        document.getElementById("cropResult").innerText = `Crop Type: ${result.crop_name}`;
        
        document.getElementById("result").style.display = "block";
    } catch (error) {
        console.error("Error in prediction:", error);
        alert("An error occurred. Please try again.");
    }
});
