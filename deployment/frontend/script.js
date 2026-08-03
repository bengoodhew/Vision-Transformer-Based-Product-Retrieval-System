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
        "http://localhost:8000/search",
        {
            method: "POST",
            body: formData
        }
    );


    const data = await response.json();


    document.getElementById("results").textContent = data.results;
}