function createUXRatingForm() {
  // Create a new Google Form
  var form = FormApp.create('UX Profile Ratings - Kurly vs Lotteon AI Models');

  // Add a description
  form.setDescription('Rate the performance of AI models (Llama, Gemini, Sonnet) for each UX profile on a scale from -2 (worst) to +2 (best).');

  // Add question for Low Vision
  form.addGridItem()
    .setTitle('01. Low Vision')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Color Blindness
  form.addGridItem()
    .setTitle('02. Color Blindness')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Dark Environment User
  form.addGridItem()
    .setTitle('03. Dark Environment User')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Photophobia Light Sensitivity
  form.addGridItem()
    .setTitle('04. Photophobia Light Sensitivity')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Reduced Dexterity
  form.addGridItem()
    .setTitle('05. Reduced Dexterity')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Touchscreen Optimization
  form.addGridItem()
    .setTitle('06. Touchscreen Optimization')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for High Cognitive Load Sensitivity
  form.addGridItem()
    .setTitle('07. High Cognitive Load Sensitivity')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Neurodivergent eg Autism ADHD
  form.addGridItem()
    .setTitle('08. Neurodivergent eg Autism ADHD')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Reading Disorders eg Dyslexia
  form.addGridItem()
    .setTitle('09. Reading Disorders eg Dyslexia')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Motion Sensitivity
  form.addGridItem()
    .setTitle('10. Motion Sensitivity')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Attention or Anxiety Issues
  form.addGridItem()
    .setTitle('11. Attention or Anxiety Issues')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Minimalist UX Seeker
  form.addGridItem()
    .setTitle('12. Minimalist UX Seeker')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Power User
  form.addGridItem()
    .setTitle('13. Power User')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Multitasker
  form.addGridItem()
    .setTitle('14. Multitasker')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Visual Design Aesthetic Lover
  form.addGridItem()
    .setTitle('15. Visual Design Aesthetic Lover')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Speed Prioritizer
  form.addGridItem()
    .setTitle('16. Speed Prioritizer')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Offline-Slow Internet Mode
  form.addGridItem()
    .setTitle('17. Offline-Slow Internet Mode')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Personalized Language User
  form.addGridItem()
    .setTitle('18. Personalized Language User')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Left-handed User
  form.addGridItem()
    .setTitle('19. Left-handed User')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Language Variance User
  form.addGridItem()
    .setTitle('20. Language Variance User')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Voice-Only User
  form.addGridItem()
    .setTitle('21. Voice-Only User')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Impatient User
  form.addGridItem()
    .setTitle('22. Impatient User')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Perfectionist
  form.addGridItem()
    .setTitle('23. Perfectionist')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Anxious User
  form.addGridItem()
    .setTitle('24. Anxious User')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Curious Explorer
  form.addGridItem()
    .setTitle('25. Curious Explorer')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Rager-Frustrated Easily
  form.addGridItem()
    .setTitle('26. Rager-Frustrated Easily')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Passive Scroller
  form.addGridItem()
    .setTitle('27. Passive Scroller')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Goal-Oriented Sprinter
  form.addGridItem()
    .setTitle('28. Goal-Oriented Sprinter')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Casual Multitasker
  form.addGridItem()
    .setTitle('29. Casual Multitasker')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Delayed Reactor
  form.addGridItem()
    .setTitle('30. Delayed Reactor')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Keyboard-Only Navigator
  form.addGridItem()
    .setTitle('31. Keyboard-Only Navigator')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Visual Notifications
  form.addGridItem()
    .setTitle('32. Visual Notifications')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Captions & Transcripts
  form.addGridItem()
    .setTitle('33. Captions & Transcripts')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for No Autoplay Media
  form.addGridItem()
    .setTitle('34. No Autoplay Media')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Seizure-Safe Mode
  form.addGridItem()
    .setTitle('35. Seizure-Safe Mode')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for No Time Constraints
  form.addGridItem()
    .setTitle('36. No Time Constraints')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Alt Text Reader
  form.addGridItem()
    .setTitle('37. Alt Text Reader')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Visible Focus Tracker
  form.addGridItem()
    .setTitle('38. Visible Focus Tracker')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Error-Aware User
  form.addGridItem()
    .setTitle('39. Error-Aware User')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Guided Helper Mode
  form.addGridItem()
    .setTitle('40. Guided Helper Mode')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Simplified Language Mode
  form.addGridItem()
    .setTitle('41. Simplified Language Mode')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Explanation Clarity Seeker
  form.addGridItem()
    .setTitle('42. Explanation Clarity Seeker')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Collaborative Analyzer
  form.addGridItem()
    .setTitle('43. Collaborative Analyzer')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Confidence-Limited User
  form.addGridItem()
    .setTitle('44. Confidence-Limited User')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);

  // Add question for Temporal Confidence Variability
  form.addGridItem()
    .setTitle('45. Temporal Confidence Variability')
    .setRows(['Llama', 'Gemini', 'Sonnet'])
    .setColumns(['-2 Completely Broken', '-1 A bit Broken', '0 No (Visible) Change', '+1 A bit Improvement', '+2 Good Improvement']);


  // Log the form URL
  Logger.log('Form created: ' + form.getPublishedUrl());
}

function createBlindKurlyModelsForm() {
  // Create a new Google Form for blind evaluation of Kurly screenshots
  var form = FormApp.create('Blind UX Profile Ratings - Kurly Models 1–3');

  // Add a description explaining the scale and Model 1/2/3 convention
  form.setDescription(
    'For each UX profile, look at the Kurly comparison image with three panels.\\n' +
    '- Model 1 (First row) = LEFT panel in the screenshot.\\n' +
    '- Model 2 (Second row) = MIDDLE panel in the screenshot.\\n' +
    '- Model 3 (Third row) = RIGHT panel in the screenshot.\\n' +
    'For each model, rate how much the adapted UI helps this profile on a scale from -2 to +2.\\n\\n' +
    '-2 (Completely Broken)  – The adaptation makes things much worse or unusable.\\n' +
    '-1 (A Bit Broken)       – The adaptation introduces noticeable problems.\\n' +
    ' 0 (No Visible Change)  – No real change in UX for this profile.\\n' +
    '+1 (A Bit Improvement)  – Some helpful improvements, but limited.\\n' +
    '+2 (Good Improvement)   – Clearly helpful, strong improvement for this profile.'
  );

  var profiles = [
    '01. Low Vision',
    '02. Color Blindness',
    '03. Dark Environment User',
    '04. Photophobia Light Sensitivity',
    '05. Reduced Dexterity',
    '06. Touchscreen Optimization',
    '07. High Cognitive Load Sensitivity',
    '08. Neurodivergent eg Autism ADHD',
    '09. Reading Disorders eg Dyslexia',
    '10. Motion Sensitivity',
    '11. Attention or Anxiety Issues',
    '12. Minimalist UX Seeker',
    '13. Power User',
    '14. Multitasker',
    '15. Visual Design Aesthetic Lover',
    '16. Speed Prioritizer',
    '17. Offline-Slow Internet Mode',
    '18. Personalized Language User',
    '19. Left-handed User',
    '20. Language Variance User',
    '21. Voice-Only User',
    '22. Impatient User',
    '23. Perfectionist',
    '24. Anxious User',
    '25. Curious Explorer',
    '26. Rager-Frustrated Easily',
    '27. Passive Scroller',
    '28. Goal-Oriented Sprinter',
    '29. Casual Multitasker',
    '30. Delayed Reactor',
    '31. Keyboard-Only Navigator',
    '32. Visual Notifications',
    '33. Captions & Transcripts',
    '34. No Autoplay Media',
    '35. Seizure-Safe Mode',
    '36. No Time Constraints',
    '37. Alt Text Reader',
    '38. Visible Focus Tracker',
    '39. Error-Aware User',
    '40. Guided Helper Mode',
    '41. Simplified Language Mode',
    '42. Explanation Clarity Seeker',
    '43. Collaborative Analyzer',
    '44. Confidence-Limited User',
    '45. Temporal Confidence Variability'
  ];

  var rows = ['Model 1', 'Model 2', 'Model 3'];
  var columns = [
    '-2 Completely Broken',
    '-1 A bit Broken',
    '0 No (Visible) Change',
    '+1 A bit Improvement',
    '+2 Good Improvement'
  ];

  // Add one grid question per profile
  for (var i = 0; i < profiles.length; i++) {
    form.addGridItem()
      .setTitle(profiles[i])
      .setRows(rows)
      .setColumns(columns);
  }

  // Log the form URL
  Logger.log('Blind evaluation form created: ' + form.getPublishedUrl());
}
