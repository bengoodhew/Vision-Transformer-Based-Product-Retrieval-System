const API_URL = "http://localhost:8000/search"

const input = document.getElementById("imageInput");
const preview = document.getElementById("preview");

input.addEventListener("change", () => {

    const file = input.files[0];

    if (file) {
        preview.src = URL.createObjectURL(file);
    }

});


async function searchImage() {

    const file = input.files[0];

    if (!file) {
        alert("Choose an image first");
        return;
    }


    const formData = new FormData();
    formData.append("file", file);

    
    const response = await fetch(
        API_URL,
        {
            method: "POST",
            body: formData
        }
    );


    const data = await response.json();


    document.getElementById("results").textContent = data.results;
}