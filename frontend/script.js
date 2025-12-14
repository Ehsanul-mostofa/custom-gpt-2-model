async function runInference() {
  const prompt = document.getElementById("prompt").value;
  const model = document.getElementById("model-select").value;

  const responseDiv = document.getElementById("output");
  const usageTableBody = document.querySelector("#usage-table tbody");
  const energyInfo = document.getElementById("energy-info");

  responseDiv.textContent = "Generating...";

  try {
    const res = await fetch("/inference", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ prompt, model }),
    });

    const data = await res.json();

    responseDiv.textContent = data.response;

    // Populate memory usage table
    usageTableBody.innerHTML = "";
    data.usage.forEach((item) => {
      const row = document.createElement("tr");
      row.innerHTML = `<td>${item.layer}</td><td>${item.memory}</td>`;
      usageTableBody.appendChild(row);
    });

    // Energy info
    energyInfo.textContent = `Energy Consumption: ${data.energy}`;

  } catch (err) {
    responseDiv.textContent = "Error: " + err.message;
    usageTableBody.innerHTML = "";
    energyInfo.textContent = "Energy Consumption: -- kg CO₂";
  }
}
