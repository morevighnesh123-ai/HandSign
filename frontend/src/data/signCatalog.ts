export interface AlphabetEntry {
  letter: string;
  name: string;
  type: 'static' | 'dynamic';
  fingers: [number, number, number, number, number];
  secondaryFingers?: [number, number, number, number, number];
  twoHands?: boolean;
  touching?: boolean;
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

// Empirically matched to the trained RealSign (A-Z), ISLAN (dynamic J/Z), and static_numbers (0-9) ISL models.
export const ALPHABET_DATA: AlphabetEntry[] = [
  { letter: 'A', name: 'Letter A', type: 'static', twoHands: true, touching: true, fingers: [1, 0, 0, 0, 0], secondaryFingers: [1, 0, 0, 0, 0], curve: false, tip: 'Two-hand ISL A: raise both thumbs upward and bring the thumb tips or sides together in front of the chest.' },
  { letter: 'B', name: 'Letter B', type: 'static', twoHands: true, touching: true, fingers: [1, 1, 0, 0, 0], secondaryFingers: [1, 1, 0, 0, 0], curve: true, tip: 'Two-hand ISL B: form rounded loops with thumb and index on both hands and touch them side by side.' },
  { letter: 'C', name: 'Letter C', type: 'static', twoHands: false, fingers: [1, 1, 1, 1, 1], curve: true, tip: 'One-hand ISL C: curve thumb and all four fingers smoothly into an open C-arc facing sideways.' },
  { letter: 'D', name: 'Letter D', type: 'static', twoHands: true, touching: true, fingers: [0, 1, 0, 0, 0], secondaryFingers: [1, 1, 0, 0, 0], curve: true, tip: 'Two-hand ISL D: hold one index straight up and place the opposite curved thumb-and-index C-arc against it.' },
  { letter: 'E', name: 'Letter E', type: 'static', twoHands: true, touching: true, fingers: [0, 1, 0, 0, 0], secondaryFingers: [0, 1, 0, 0, 0], curve: true, tip: 'Two-hand ISL E: curve the dominant index tip to rest onto the extended opposite index finger.' },
  { letter: 'F', name: 'Letter F', type: 'static', twoHands: true, touching: true, fingers: [0, 1, 1, 0, 0], secondaryFingers: [0, 1, 1, 0, 0], curve: false, tip: 'Two-hand ISL F: lay extended index and middle fingers orthogonally across the opposite index and middle.' },
  { letter: 'G', name: 'Letter G', type: 'static', twoHands: false, fingers: [0, 0, 0, 0, 0], curve: false, tip: 'One-hand ISL G: form a compact closed fist cleanly upright at torso or shoulder height.' },
  { letter: 'H', name: 'Letter H', type: 'static', twoHands: true, touching: true, fingers: [1, 1, 1, 1, 1], secondaryFingers: [1, 1, 1, 1, 1], curve: false, tip: 'Two-hand ISL H: sweep one flat open hand lightly along the open palm of the supporting hand.' },
  { letter: 'I', name: 'Letter I', type: 'static', twoHands: false, fingers: [0, 1, 0, 0, 0], curve: false, tip: 'One-hand ISL I: raise your index finger straight upward while curling thumb, middle, ring, and pinky.' },
  { letter: 'J', name: 'Letter J (Dynamic)', type: 'dynamic', twoHands: true, touching: true, fingers: [0, 1, 0, 0, 0], secondaryFingers: [1, 1, 1, 1, 1], curve: false, tip: 'Two-hand dynamic J: glide the extended index down the open opposite palm and curve outward into a J-hook, then hold briefly.' },
  { letter: 'K', name: 'Letter K', type: 'static', twoHands: true, touching: true, fingers: [0, 1, 0, 0, 0], secondaryFingers: [0, 1, 0, 0, 0], curve: true, tip: 'Two-hand ISL K: hook the dominant index finger cleanly against the side of the upright opposite index finger.' },
  { letter: 'L', name: 'Letter L', type: 'static', twoHands: false, fingers: [1, 1, 0, 0, 0], curve: false, tip: 'One-hand ISL L: extend index straight upward and thumb sideways at a crisp 90-degree angle.' },
  { letter: 'M', name: 'Letter M', type: 'static', twoHands: true, touching: true, fingers: [0, 1, 1, 1, 0], secondaryFingers: [1, 1, 1, 1, 1], curve: false, tip: 'Two-hand ISL M: place index, middle, and ring fingers cleanly across the open opposite palm.' },
  { letter: 'N', name: 'Letter N', type: 'static', twoHands: false, fingers: [0, 1, 1, 0, 0], curve: false, tip: 'ISL N: place two fingers (index and middle) downward or across the supporting hand.' },
  { letter: 'O', name: 'Letter O', type: 'static', twoHands: false, fingers: [1, 1, 1, 1, 1], curve: true, tip: 'One-hand ISL O: touch all curved fingertips cleanly to the thumb tip to form an O-loop.' },
  { letter: 'P', name: 'Letter P', type: 'static', twoHands: true, touching: true, fingers: [0, 1, 0, 0, 0], secondaryFingers: [1, 1, 0, 0, 0], curve: true, tip: 'Two-hand ISL P: touch a thumb-and-index loop sideways onto the top tip of the upright index finger.' },
  { letter: 'Q', name: 'Letter Q', type: 'static', twoHands: true, touching: true, fingers: [1, 1, 0, 0, 0], secondaryFingers: [0, 1, 0, 0, 0], curve: true, tip: 'Two-hand ISL Q: form a thumb-index O-ring with one hand and hook the opposite index through or beside it.' },
  { letter: 'R', name: 'Letter R', type: 'static', twoHands: false, fingers: [1, 1, 1, 1, 1], curve: true, tip: 'ISL R: curve open palm into a soft R-arch resting beside or toward the opposite palm.' },
  { letter: 'S', name: 'Letter S', type: 'static', twoHands: true, touching: true, fingers: [0, 0, 0, 0, 1], secondaryFingers: [0, 0, 0, 0, 1], curve: true, tip: 'Two-hand ISL S: hook the curled pinky fingers of both hands cleanly together in front of the torso.' },
  { letter: 'T', name: 'Letter T', type: 'static', twoHands: false, fingers: [0, 1, 0, 0, 0], curve: false, tip: 'ISL T: hold the extended index finger vertical (pointing up/down) in clear camera view.' },
  { letter: 'U', name: 'Letter U', type: 'static', twoHands: false, fingers: [1, 1, 0, 0, 0], curve: true, tip: 'One-hand ISL U: curve thumb and index finger cleanly sideways into an open U-cup.' },
  { letter: 'V', name: 'Letter V', type: 'static', twoHands: false, fingers: [0, 1, 1, 0, 0], curve: false, tip: 'One-hand ISL V: spread index and middle fingers upright in a clean V while folding remaining digits.' },
  { letter: 'W', name: 'Letter W', type: 'static', twoHands: false, fingers: [1, 1, 1, 0, 1], curve: false, tip: 'ISL W: spread fingers apart clearly (with interlocking thumbs in two-hand variants) facing the camera.' },
  { letter: 'X', name: 'Letter X', type: 'static', twoHands: true, touching: true, fingers: [0, 1, 0, 0, 0], secondaryFingers: [0, 1, 0, 0, 0], curve: false, tip: 'Two-hand ISL X: cross both extended index fingers cleanly into an X-shape at chest height.' },
  { letter: 'Y', name: 'Letter Y', type: 'static', twoHands: false, fingers: [1, 1, 0, 0, 0], curve: false, tip: 'ISL Y: extend thumb outward into the index crotch with index raised clearly toward the lens.' },
  { letter: 'Z', name: 'Letter Z (Dynamic)', type: 'dynamic', twoHands: false, fingers: [0, 1, 0, 0, 0], curve: false, tip: 'Dynamic motion sign Z: extend index finger and trace a crisp 3-stroke Z in mid-air, then lower or pause.' },
];

export const NUMBERS_DATA: NumberEntry[] = [
  { num: '0', name: 'Zero', fingers: [1, 1, 1, 1, 1], curve: true, desc: 'Form a closed circular O by meeting all four curved fingertips with the thumb.' },
  { num: '1', name: 'One', fingers: [0, 1, 0, 0, 0], curve: false, desc: 'Extend the index finger straight up; fold middle, ring, and pinky with thumb tucked.' },
  { num: '2', name: 'Two', fingers: [0, 1, 1, 0, 0], curve: false, desc: 'Raise index and middle fingers cleanly upward with ring and pinky folded.' },
  { num: '3', name: 'Three', fingers: [0, 1, 1, 1, 0], curve: false, desc: 'Extend index, middle, and ring fingers cleanly upward while folding thumb and pinky.' },
  { num: '4', name: 'Four', fingers: [0, 1, 1, 1, 1], curve: false, desc: 'Spread index, middle, ring, and pinky fingers upright with the thumb folded across palm.' },
  { num: '5', name: 'Five', fingers: [1, 1, 1, 1, 1], curve: false, desc: 'Open hand fully with all five digits relaxed and evenly separated.' },
  { num: '6', name: 'Six', fingers: [0, 0, 0, 0, 1], curve: false, desc: 'ISL Six: raise only the pinky finger straight upward with all other fingers curled cleanly.' },
  { num: '7', name: 'Seven', fingers: [1, 1, 0, 0, 0], curve: false, desc: 'ISL Seven: extend thumb and index finger cleanly outward while curling the remaining three.' },
  { num: '8', name: 'Eight', fingers: [1, 1, 1, 0, 0], curve: false, desc: 'ISL Eight: extend thumb, index, and middle fingers cleanly while folding ring and pinky.' },
  { num: '9', name: 'Nine', fingers: [1, 0, 0, 0, 0], curve: false, desc: 'ISL Nine: raise the thumb straight upward on a closed fist cleanly facing the lens.' },
];

export const WORD_GESTURE_CATALOG: WordGestureMeta[] = [
  { id: 'w-hello', name: 'HELLO', category: 'Greetings', difficulty: 'Beginner', trajectory: 'converge', desc: 'Common greeting recognized via upper-body and hand configuration cues.', movement: 'Raise open hand near forehead/temple and wave or salute outward smoothly.', bodyAwareCue: 'Upper torso + head/shoulder height + palm wave' },
  { id: 'w-thankyou', name: 'THANK YOU', category: 'Politeness', difficulty: 'Beginner', trajectory: 'forward', desc: 'Expression of gratitude starting near chin/mouth and moving forward.', movement: 'Start flat fingertips near the chin and arc forward smoothly away from the face.', bodyAwareCue: 'Chin & mouth proximity + forward displacement' },
  { id: 'w-help', name: 'HELP', category: 'Assistance', difficulty: 'Intermediate', trajectory: 'lift', desc: 'Two-hand support gesture with vertical lift above chest level.', movement: 'Support one closed hand on the opposite flat palm and lift both upward together.', bodyAwareCue: 'Two-hand interaction + chest height change' },
  { id: 'w-sorry', name: 'SORRY', category: 'Politeness', difficulty: 'Intermediate', trajectory: 'circle', desc: 'Apology gesture traced over the upper chest region.', movement: 'Place hand over center chest and make a steady circular motion.', bodyAwareCue: 'Chest reference proximity + compact rotation' },
  { id: 'w-goodmorning', name: 'GOOD MORNING', category: 'Greetings', difficulty: 'Intermediate', trajectory: 'forward', desc: 'Morning sun-bloom greeting near shoulder/face level.', movement: 'Open gathered fingertips outward like a rising morning flower or sun above shoulder level.', bodyAwareCue: 'Shoulder-to-face arc + finger bloom' },
  { id: 'w-welcome', name: 'WELCOME', category: 'Greetings', difficulty: 'Beginner', trajectory: 'converge', desc: 'Welcoming gesture drawing open hand(s) smoothly toward the chest.', movement: 'Extend open palm forward and sweep smoothly inward or together toward the chest.', bodyAwareCue: 'Torso approach vector + chest reference' },
  { id: 'w-family', name: 'FAMILY', category: 'People', difficulty: 'Intermediate', trajectory: 'circle', desc: 'Two-hand circular grouping gesture around chest space.', movement: 'Trace an outward-and-inward circle uniting both hands in front of the torso.', bodyAwareCue: 'Two-hand loop + chest symmetry' },
  { id: 'w-student', name: 'STUDENT', category: 'People', difficulty: 'Intermediate', trajectory: 'lift', desc: 'Learning/book pickup motion raised toward head height.', movement: 'Cup palm in neutral space and lift fingers up toward forehead.', bodyAwareCue: 'Palm-to-forehead vertical arc' },
  { id: 'w-school', name: 'SCHOOL', category: 'Places', difficulty: 'Beginner', trajectory: 'tap', desc: 'Two-hand rhythmically meeting palm gesture at chest level.', movement: 'Bring flat palms together cleanly twice in front of upper chest.', bodyAwareCue: 'Two-hand chest-level contact pulses' },
  { id: 'w-work', name: 'WORK', category: 'Daily Life', difficulty: 'Beginner', trajectory: 'tap', desc: 'Two-hand wrist/knuckle tap gesture in front of torso.', movement: 'Tap dominant fist cleanly onto non-dominant fist wrist at torso height.', bodyAwareCue: 'Two-hand vertical contact + wrist offset' },
  { id: 'w-name', name: 'NAME', category: 'Identity', difficulty: 'Beginner', trajectory: 'tap', desc: 'Two-finger cross tap in neutral torso space.', movement: 'Rest extended two-finger shape lightly across the non-dominant fingers.', bodyAwareCue: 'Two-hand crisp mid-torso alignment' },
  { id: 'w-food', name: 'FOOD', category: 'Everyday', difficulty: 'Beginner', trajectory: 'mouth', desc: 'Hand-to-mouth eating cue.', movement: 'Bring gathered fingertips briefly toward mouth level.', bodyAwareCue: 'Mouth anchor distance + compact hold' },
  { id: 'w-drink', name: 'DRINK', category: 'Everyday', difficulty: 'Beginner', trajectory: 'mouth', desc: 'Curved C-hand tilted toward mouth as if drinking.', movement: 'Tilt C-shaped hand smoothly up toward the mouth.', bodyAwareCue: 'Mouth anchor proximity + wrist tilt' },
  { id: 'w-yesterday', name: 'YESTERDAY', category: 'Time', difficulty: 'Intermediate', trajectory: 'backward', desc: 'Past-time sign curving hand smoothly backward past the cheek or over the shoulder.', movement: 'Raise hand beside cheek or shoulder with palm/thumb angled back and sweep backward cleanly.', bodyAwareCue: 'Cheek/shoulder lateral offset + backward trajectory' },
  { id: 'w-night', name: 'NIGHT', category: 'Time', difficulty: 'Intermediate', trajectory: 'down', desc: 'Darkness/night downward arc in front of chest and face.', movement: 'Sweep hand(s) smoothly downward in front of upper torso.', bodyAwareCue: 'Face-to-chest downward trajectory' },
  { id: 'w-me', name: 'I', category: 'Pronouns', difficulty: 'Beginner', trajectory: 'backward', desc: 'First-person pronoun pointing smoothly to your chest.', movement: 'Extend index finger inward and point steadily toward the center of your chest.', bodyAwareCue: 'Index-pointing + minimal chest distance' },
  { id: 'w-you', name: 'YOU', category: 'Pronouns', difficulty: 'Beginner', trajectory: 'forward', desc: 'Second-person pronoun pointing cleanly forward toward the listener/camera.', movement: 'Extend index finger forward straight toward the camera, keeping middle through pinky curled.', bodyAwareCue: 'Index isolation + forward Z projection' },
  { id: 'w-love', name: 'LOVE', category: 'Emotions', difficulty: 'Beginner', trajectory: 'converge', desc: 'Two-hand crossed-arm affection sign held over the chest.', movement: 'Cross both closed or lightly cupped hands gently over the upper chest.', bodyAwareCue: 'Two-hand chest convergence + symmetrical hold' },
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
