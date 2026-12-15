export interface AlphabetEntry {
  letter: string;
  name: string;
  type: 'static' | 'dynamic';
  fingers: [number, number, number, number, number];
  curve: boolean;
  tip: string;
}

export interface NumberEntry {
  num: string;
  name: string;
  fingers: [number, number, number, number, number];
  curve: boolean;
  desc: string;
}

export interface WordGestureMeta {
  id: string;
  name: string;
  category: string;
  difficulty: 'Beginner' | 'Intermediate';
  trajectory: string;
  desc: string;
  movement: string;
  bodyAwareCue: string;
}

export const ALPHABET_DATA: AlphabetEntry[] = [
  { letter: 'A', name: 'Letter A', type: 'static', fingers: [1, 0, 0, 0, 0], curve: false, tip: 'Closed fist with thumb resting neatly along the outer side of the index knuckle.' },
  { letter: 'B', name: 'Letter B', type: 'static', fingers: [0, 1, 1, 1, 1], curve: false, tip: 'Four fingers extended straight and held together; thumb folded across the palm.' },
  { letter: 'C', name: 'Letter C', type: 'static', fingers: [1, 1, 1, 1, 1], curve: true, tip: 'Curve thumb and all four fingers smoothly into an open C-arc facing sideways.' },
  { letter: 'D', name: 'Letter D', type: 'static', fingers: [0, 1, 0, 0, 0], curve: false, tip: 'Index finger extended vertically; thumb touches tips of folded middle, ring, and pinky.' },
  { letter: 'E', name: 'Letter E', type: 'static', fingers: [0, 0, 0, 0, 0], curve: true, tip: 'Curl fingertips down toward the upper edge of the tucked thumb.' },
  { letter: 'F', name: 'Letter F', type: 'static', fingers: [0, 0, 1, 1, 1], curve: false, tip: 'Index and thumb form a closed ring while middle, ring, and pinky fan upward.' },
  { letter: 'G', name: 'Letter G', type: 'static', fingers: [1, 1, 0, 0, 0], curve: false, tip: 'Index and thumb held horizontally parallel, pointing sideways across the torso.' },
  { letter: 'H', name: 'Letter H', type: 'static', fingers: [0, 1, 1, 0, 0], curve: false, tip: 'Index and middle fingers extended together horizontally; remaining fingers folded.' },
  { letter: 'I', name: 'Letter I', type: 'static', fingers: [0, 0, 0, 0, 1], curve: false, tip: 'Raise the pinky finger straight upward while thumb wraps across the folded fingers.' },
  { letter: 'J', name: 'Letter J (Dynamic)', type: 'dynamic', fingers: [0, 0, 0, 0, 1], curve: false, tip: 'Dynamic movement-based sign: start in the I handshape and trace a smooth J-hook with the pinky, then pause.' },
  { letter: 'K', name: 'Letter K', type: 'static', fingers: [1, 1, 1, 0, 0], curve: false, tip: 'Index and middle form a slight V while thumb presses firmly between their base joints.' },
  { letter: 'L', name: 'Letter L', type: 'static', fingers: [1, 1, 0, 0, 0], curve: false, tip: 'Index straight up and thumb extended outward at a crisp 90-degree angle.' },
  { letter: 'M', name: 'Letter M', type: 'static', fingers: [0, 0, 0, 0, 0], curve: false, tip: 'Tuck thumb beneath the index, middle, and ring fingers folded over it.' },
  { letter: 'N', name: 'Letter N', type: 'static', fingers: [0, 0, 0, 0, 0], curve: false, tip: 'Tuck thumb beneath the index and middle fingers folded downward.' },
  { letter: 'O', name: 'Letter O', type: 'static', fingers: [1, 1, 1, 1, 1], curve: true, tip: 'Touch all four curved fingertips neatly to the tip of the thumb to form an O-loop.' },
  { letter: 'P', name: 'Letter P', type: 'static', fingers: [1, 1, 1, 0, 0], curve: false, tip: 'Inverted K handshape angled gently downward with thumb against middle finger.' },
  { letter: 'Q', name: 'Letter Q', type: 'static', fingers: [1, 1, 0, 0, 0], curve: false, tip: 'Downward-angled thumb and index pinch oriented toward the floor.' },
  { letter: 'R', name: 'Letter R', type: 'static', fingers: [0, 1, 1, 0, 0], curve: false, tip: 'Cross middle finger cleanly behind the raised index finger; thumb holds ring and pinky.' },
  { letter: 'S', name: 'Letter S', type: 'static', fingers: [0, 0, 0, 0, 0], curve: false, tip: 'Compact closed fist with thumb folded across the front of the knuckles.' },
  { letter: 'T', name: 'Letter T', type: 'static', fingers: [0, 0, 0, 0, 0], curve: false, tip: 'Closed fist with thumb tip peeking cleanly between the index and middle fingers.' },
  { letter: 'U', name: 'Letter U', type: 'static', fingers: [0, 1, 1, 0, 0], curve: false, tip: 'Index and middle fingers held straight upward and pressed closely together.' },
  { letter: 'V', name: 'Letter V', type: 'static', fingers: [0, 1, 1, 0, 0], curve: false, tip: 'Index and middle fingers separated cleanly into a vertical V shape.' },
  { letter: 'W', name: 'Letter W', type: 'static', fingers: [0, 1, 1, 1, 0], curve: false, tip: 'Index, middle, and ring fingers spread upright; thumb anchors the pinky.' },
  { letter: 'X', name: 'Letter X', type: 'static', fingers: [0, 1, 0, 0, 0], curve: true, tip: 'Raise index finger and bend its upper two joints into a tight hook.' },
  { letter: 'Y', name: 'Letter Y', type: 'static', fingers: [1, 0, 0, 0, 1], curve: false, tip: 'Extend thumb and pinky outward simultaneously while keeping center three fingers folded.' },
  { letter: 'Z', name: 'Letter Z (Dynamic)', type: 'dynamic', fingers: [0, 1, 0, 0, 0], curve: false, tip: 'Dynamic movement-based sign: extend index finger and trace a crisp 3-stroke Z in mid-air, then pause.' },
];

export const NUMBERS_DATA: NumberEntry[] = [
  { num: '0', name: 'Zero', fingers: [1, 1, 1, 1, 1], curve: true, desc: 'Form a closed circular O by meeting all four curved fingertips with the thumb.' },
  { num: '1', name: 'One', fingers: [0, 1, 0, 0, 0], curve: false, desc: 'Extend the index finger straight up; remaining fingers folded with thumb secured.' },
  { num: '2', name: 'Two', fingers: [0, 1, 1, 0, 0], curve: false, desc: 'Raise index and middle fingers in a relaxed V facing forward.' },
  { num: '3', name: 'Three', fingers: [1, 1, 1, 0, 0], curve: false, desc: 'Extend thumb, index, and middle fingers cleanly while folding ring and pinky.' },
  { num: '4', name: 'Four', fingers: [0, 1, 1, 1, 1], curve: false, desc: 'Spread all four fingers upright with the thumb tucked flat across the palm.' },
  { num: '5', name: 'Five', fingers: [1, 1, 1, 1, 1], curve: false, desc: 'Open hand fully with all five digits relaxed and evenly separated.' },
  { num: '6', name: 'Six', fingers: [0, 1, 1, 1, 0], curve: false, desc: 'Touch thumb tip to pinky tip while keeping index, middle, and ring raised.' },
  { num: '7', name: 'Seven', fingers: [0, 1, 1, 0, 1], curve: false, desc: 'Touch thumb tip to ring finger tip; keep index, middle, and pinky extended.' },
  { num: '8', name: 'Eight', fingers: [0, 1, 0, 1, 1], curve: false, desc: 'Touch thumb tip to middle finger tip; keep index, ring, and pinky extended.' },
  { num: '9', name: 'Nine', fingers: [0, 0, 1, 1, 1], curve: false, desc: 'Touch thumb tip to index finger tip while extending middle, ring, and pinky.' },
];

export const WORD_GESTURE_CATALOG: WordGestureMeta[] = [
  { id: 'w-hello', name: 'HELLO', category: 'Greetings', difficulty: 'Beginner', trajectory: 'converge', desc: 'Common greeting recognized via upper-body and hand configuration cues.', movement: 'Raise open hand near head/shoulder level or bring palms together cleanly.', bodyAwareCue: 'Upper torso + shoulder midpoint + hand sweep' },
  { id: 'w-thankyou', name: 'THANK YOU', category: 'Politeness', difficulty: 'Beginner', trajectory: 'forward', desc: 'Expression of gratitude starting near chin/mouth and moving forward.', movement: 'Start flat fingertips near the chin and arc forward smoothly away from the face.', bodyAwareCue: 'Chin & mouth proximity + forward displacement' },
  { id: 'w-help', name: 'HELP', category: 'Assistance', difficulty: 'Intermediate', trajectory: 'lift', desc: 'Two-hand support gesture with vertical lift above chest level.', movement: 'Support one closed hand on the opposite flat palm and lift both upward together.', bodyAwareCue: 'Two-hand interaction + chest height change' },
  { id: 'w-sorry', name: 'SORRY', category: 'Politeness', difficulty: 'Intermediate', trajectory: 'circle', desc: 'Apology gesture traced over the upper chest region.', movement: 'Place hand over center chest and make a steady circular motion.', bodyAwareCue: 'Chest reference proximity + compact rotation' },
  { id: 'w-goodmorning', name: 'GOOD MORNING', category: 'Greetings', difficulty: 'Intermediate', trajectory: 'forward', desc: 'Two-part morning greeting across face and upper torso.', movement: 'Move from lower chin outward, then sweep arm upward like sunrise.', bodyAwareCue: 'Chin-to-torso transition + forearm elevation' },
  { id: 'w-welcome', name: 'WELCOME', category: 'Greetings', difficulty: 'Beginner', trajectory: 'converge', desc: 'Welcoming gesture drawing open hand inward toward torso.', movement: 'Extend open palm forward and sweep smoothly inward toward the chest.', bodyAwareCue: 'Torso approach vector + chest reference' },
  { id: 'w-family', name: 'FAMILY', category: 'People', difficulty: 'Intermediate', trajectory: 'circle', desc: 'Two-hand circular grouping gesture around chest space.', movement: 'Trace an outward-and-inward circle uniting both hands in front of the torso.', bodyAwareCue: 'Two-hand loop + chest symmetry' },
  { id: 'w-student', name: 'STUDENT', category: 'People', difficulty: 'Intermediate', trajectory: 'lift', desc: 'Learning/book pickup motion raised toward head height.', movement: 'Cup palm in neutral space and lift fingers up toward forehead.', bodyAwareCue: 'Palm-to-forehead vertical arc' },
  { id: 'w-school', name: 'SCHOOL', category: 'Places', difficulty: 'Beginner', trajectory: 'tap', desc: 'Two-hand rhythmically meeting palm gesture at chest level.', movement: 'Bring flat palms together cleanly twice in front of upper chest.', bodyAwareCue: 'Two-hand chest-level contact pulses' },
  { id: 'w-work', name: 'WORK', category: 'Daily Life', difficulty: 'Beginner', trajectory: 'tap', desc: 'Two-hand wrist/knuckle tap gesture in front of torso.', movement: 'Tap dominant fist cleanly onto non-dominant fist wrist at torso height.', bodyAwareCue: 'Two-hand vertical contact + wrist offset' },
  { id: 'w-name', name: 'NAME', category: 'Identity', difficulty: 'Beginner', trajectory: 'tap', desc: 'Two-finger cross tap in neutral torso space.', movement: 'Rest extended two-finger shape lightly across the non-dominant fingers.', bodyAwareCue: 'Two-hand crisp mid-torso alignment' },
  { id: 'w-food', name: 'FOOD', category: 'Everyday', difficulty: 'Beginner', trajectory: 'mouth', desc: 'Hand-to-mouth eating cue.', movement: 'Bring gathered fingertips briefly toward mouth level.', bodyAwareCue: 'Mouth anchor distance + compact hold' },
  { id: 'w-drink', name: 'DRINK', category: 'Everyday', difficulty: 'Beginner', trajectory: 'mouth', desc: 'Curved C-hand tilted toward mouth as if drinking.', movement: 'Tilt C-shaped hand smoothly up toward the mouth.', bodyAwareCue: 'Mouth anchor proximity + wrist tilt' },
  { id: 'w-yesterday', name: 'YESTERDAY', category: 'Time', difficulty: 'Intermediate', trajectory: 'backward', desc: 'Backward shoulder-referencing past time sign.', movement: 'Gesture over or toward the shoulder backward to indicate past.', bodyAwareCue: 'Shoulder landmark proximity + backward arc' },
  { id: 'w-night', name: 'NIGHT', category: 'Time', difficulty: 'Intermediate', trajectory: 'down', desc: 'Darkness/night downward arc in front of chest and face.', movement: 'Sweep hand(s) smoothly downward in front of upper torso.', bodyAwareCue: 'Face-to-chest downward trajectory' },
];

export const REFERENCE_ONLY_GESTURES: Array<{ id: string; name: string; category: string; desc: string }> = [
  { id: 'ref-please', name: 'PLEASE', category: 'Politeness', desc: 'Reference placeholder — excluded from Word v3 due to insufficient participant-disjoint samples.' },
  { id: 'ref-yes', name: 'YES', category: 'Responses', desc: 'Reference placeholder — excluded from Word v3 pending additional training samples.' },
  { id: 'ref-no', name: 'NO', category: 'Responses', desc: 'Reference placeholder — excluded from Word v3 pending additional training samples.' },
  { id: 'ref-water', name: 'WATER', category: 'Everyday', desc: 'Reference placeholder — DRINK is supported live in Word v3.' },
];

export const DOT_FONT_5X7: Record<string, string[]> = {
  A: ['01110', '10001', '10001', '11111', '10001', '10001', '10001'],
  B: ['11110', '10001', '10001', '11110', '10001', '10001', '11110'],
  C: ['01110', '10001', '10000', '10000', '10000', '10001', '01110'],
  D: ['11100', '10010', '10001', '10001', '10001', '10010', '11100'],
  E: ['11111', '10000', '10000', '11110', '10000', '10000', '11111'],
  F: ['11111', '10000', '10000', '11110', '10000', '10000', '10000'],
  G: ['01110', '10001', '10000', '10111', '10001', '10001', '01110'],
  H: ['10001', '10001', '10001', '11111', '10001', '10001', '10001'],
  I: ['01110', '00100', '00100', '00100', '00100', '00100', '01110'],
  J: ['00111', '00010', '00010', '00010', '10010', '10010', '01100'],
  K: ['10001', '10010', '10100', '11000', '10100', '10010', '10001'],
  L: ['10000', '10000', '10000', '10000', '10000', '10000', '11111'],
  M: ['10001', '11011', '10101', '10101', '10001', '10001', '10001'],
  N: ['10001', '11001', '10101', '10011', '10001', '10001', '10001'],
  O: ['01110', '10001', '10001', '10001', '10001', '10001', '01110'],
  P: ['11110', '10001', '10001', '11110', '10000', '10000', '10000'],
  Q: ['01110', '10001', '10001', '10001', '10101', '10010', '01101'],
  R: ['11110', '10001', '10001', '11110', '10100', '10010', '10001'],
  S: ['01111', '10000', '10000', '01110', '00001', '00001', '11110'],
  T: ['11111', '00100', '00100', '00100', '00100', '00100', '00100'],
  U: ['10001', '10001', '10001', '10001', '10001', '10001', '01110'],
  V: ['10001', '10001', '10001', '10001', '10001', '01010', '00100'],
  W: ['10001', '10001', '10001', '10101', '10101', '11011', '10001'],
  X: ['10001', '10001', '01010', '00100', '01010', '10001', '10001'],
  Y: ['10001', '10001', '01010', '00100', '00100', '00100', '00100'],
  Z: ['11111', '00001', '00010', '00100', '01000', '10000', '11111'],
  '0': ['01110', '10011', '10101', '10101', '11001', '10001', '01110'],
  '1': ['00100', '01100', '00100', '00100', '00100', '00100', '01110'],
  '2': ['01110', '10001', '00001', '00110', '01000', '10000', '11111'],
  '3': ['11110', '00001', '00001', '01110', '00001', '00001', '11110'],
  '4': ['00010', '00110', '01010', '10010', '11111', '00010', '00010'],
  '5': ['11111', '10000', '11110', '00001', '00001', '10001', '01110'],
  '6': ['01110', '10000', '11110', '10001', '10001', '10001', '01110'],
  '7': ['11111', '00001', '00010', '00100', '01000', '01000', '01000'],
  '8': ['01110', '10001', '10001', '01110', '10001', '10001', '01110'],
  '9': ['01110', '10001', '10001', '01111', '00001', '00001', '01110'],
  HAND: ['01010', '01010', '11111', '11111', '11111', '01110', '00100'],
};
