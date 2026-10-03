const API_URL = "http://192.168.0.56:8000"

const input = document.getElementById("imageInput");
const preview = document.getElementById("preview");

let queryID = NaN;
input.addEventListener("change", () => {

    const file = input.files[0];

    if (file) {
        preview.src = URL.createObjectURL(file);
    }
    resetSatisfaction();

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
        `${API_URL}/search`,
        {
            method: "POST",
            body: formData
        }
    );

    const data = await response.json();

    queryID = data.queryID;

    const resultpanel = document.getElementById("results");
    
    resultpanel.textContent = data.results;

    displaySatisfaction();
    
    resultpanel.scrollIntoView({
        behaviour : "smooth",
        block : "start"
    });


}



let selectedRating = 0;

const stars = document.querySelectorAll(".star");

stars.forEach(star => {
    star.addEventListener("click", function() {

        selectedRating = Number(this.dataset.rating);

        updateStars(selectedRating);
    });
});


function updateStars(rating) {
    stars.forEach(star => {
        if (star.dataset.rating <= rating) {
            star.textContent = "★";
            star.classList.add('selected');
        } else {
            star.textContent = "☆";
            star.classList.remove('selected');
        }
    });
}

async function submitSatisfaction() {
    
    await fetch(
        `${API_URL}/satisfaction`,
        {
            method: "POST",
            body: JSON.stringify({"queryID": queryID, "score": selectedRating})
        }
    );
    displayThankYou();
    resetStars();

}


function resetStars() {
    selectedRating = 0;
    stars.forEach(star => {
        star.textContent = "☆";
        star.classList.remove('selected');
    });
}


function displaySatisfaction() {
    document.getElementById("satisfaction-panel").style.display = "block";
    document.getElementById("thank-you-message").style.display = "None";
}

function displayThankYou() {
    document.getElementById("satisfaction-panel").style.display = "None";
    document.getElementById("thank-you-message").style.display = "block";
}

function resetSatisfaction() {
    queryID = NaN
    document.getElementById("satisfaction-panel").style.display = "None";
    document.getElementById("thank-you-message").style.display = "None";
}