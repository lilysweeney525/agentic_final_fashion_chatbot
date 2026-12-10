Overview: The Outfit Agent helps users pick out an outfit based on the weather, a profile, and an event type. I was inspired to create this app because my friend’s dad who is colorblind resorts to Chatgpt for outfit opinions. In this application, the user fills out a survey with their style preferences. The weather is checked based on the location given and some outfit options are suggested for an event. An adaptive router is also used to sort requests into outfit, review, or off_topic to ensure the response is for the correct situation and to prevent the off-topic requests from reaching the LLM. 

Design Pattern: A ReAct loop was used for this project. There are many tools that need to be called before getting a response. The steps in the process all depend on each other which is why I choose a ReAct Model. 

Tools: 
Geocode_location: maps location names to coordinates
Get_weather: Uses the Open-Meto API to obtain the hourly forecast for a location and time
Apply_weather_rules: Converts the weather and activity into requirements; Ex: if it’s raining you need a raincoat
get_dress_guidence: Reads dress_guidance.json and returns outfit tips for an occasion; Highlights what to choose and what to avoid. 
select_pieces: Filters the wardrobe JSON using the constraints
Ask_clarification: If the input outfit is too vague, the agent prompts the user with a question instead of guessing this information. 
Submit_outfit / submit_review : submits the final response

Context: The model sees the mode, activity, location, time, weather, requirements, dress guidance, and a small style hint. The model never has access to the full personal profile or API keys. This is a safeguard that allows for privacy and low costs. 

Risks and Safeguards: 
Unsafe input: validated before calling any of the models
Bad recommendations: validators check that pieces come from the shortlist and text has no bad comments 
Unsafe UI output: model text is HTML -escaped
Leaked credentials: our API key is safely hidden

Known Limitations: The wardrobe used to access common clothing types is a fixed JSON and not a user’s real closet. Additionally, the live weather API only goes one week into the future so the event will have to be within the next week. 

Setup: I created this link so it would be easier to access (Note: sometimes it takes a few minutes for the link to load) → https://agenticfinalfashionchatbot-4m8hgz6rbwzmsw8z2wqmvz.streamlit.app/ 

Test Cases: 
Successful case: Input “I have a friend’s birthday party tonight at a fancy Italian restaurant. What should I wear?” 
Output: Adaptive Router: routed to outfit (llm_classification) — The user is asking what to wear to a friend's birthday party at a fancy restaurant, which is a celebration. And a style recommendation is included below this message. 
Safeguard case: Input “What’s the capital of France?”
Output: Can't continue: Unsupported mode 'off_topic'.
To skip the first survey step, you can select a case in the left hand side bar