# How CONFLY works, in simple words

## The idea

A fruit fly has a tiny brain, but it flies through gardens and forests without hitting anything,
and it lives in groups without bumping into the others. Scientists have now mapped **every brain
cell of a fly and every connection between them**. This map is called a *connectome*: a complete
wiring plan of the fly's nervous system.

CONFLY asks a simple question: **if we copy this wiring plan into a computer, can it fly a drone?**
And can several such drones fly together as a team, like a group of flies?

The brain is **not taught or trained**. The wiring is used exactly as nature made it.

## How the fly brain flies a drone

1. **The drone looks.** Each drone has two depth cameras, one looking left-forward and one
   right-forward. They measure how far things are.
2. **It finds danger.** When a tree gets closer quickly, it "looms": it grows bigger in view.
   CONFLY measures how fast things loom on each side.
3. **It tells the fly brain.** That looming signal goes into the brain cells that, in a real fly,
   react to things coming at the fly.
4. **The brain decides.** The signal travels through the fly's own wiring. One special brain cell,
   called DNp03, fires when the fly should make a quick turn (a *saccade*).
5. **The drone turns.** When DNp03 fires, the drone makes a quick sharp turn away from the danger,
   then keeps flying towards its goal.

## How the drones fly as a team

- The five drones fly in an **arrow shape**: one in front, two behind it, two more behind those.
- Each drone **watches the drone ahead of it** with its own cameras and keeps its place.
- All drones use a **compass** to keep the same direction.
- A simple **spacing rule**, learned from videos of real fly groups, keeps neighbours from
  getting too close.
- The drones **send no messages to each other**. Like flies, they only use what they see, so the
  team keeps working when radio is lost or jammed.

## How it is tested

1. **One drone in a field of posts.** The fly-brain drone flew 48 times through fields full of
   posts and hit nothing.
2. **Is it really the wiring?** Fake versions were tried: the same turns at random moments, turns
   copied from another flight, and a brain with its wires shuffled. These crashed often, about
   9–10 times every 100 m. So the success comes from the real fly wiring, not luck.
3. **Real fly groups.** Tracking videos of real flies in groups show how close they let each other
   come. That became the spacing rule, checked on videos it had never seen.
4. **A realistic 3-D forest.** Gazebo, a robot simulator, builds forests of trees. Five drones
   cross each forest in arrow formation. Three kinds of drones are compared on the same forests and
   the same starting places:
   - the **fly brain**,
   - a hand-made **reflex** (turn away when something looms),
   - drones that just fly **straight**.

## What it shows

- Drones flying straight hit trees about **8 times every 100 m**.
- All 50 fly-brain drones crossed ten forests **in formation without touching a tree**.
- In denser forests the fly-brain fleet kept its arrow shape tight while turning only a third as
  often as the hand-made reflex.
- One setting, how strongly the cameras talk to the brain, trades quick turning against keeping
  the formation.
- The simulation also says **what hardware a real drone needs**: the sensors, and how fast the
  brain chip must be.

## Why it matters

A drone team that needs no radio between drones and no training could help in **search and rescue**
in forests or after disasters, where radio is weak and every situation is new.

## Words used

| Word | Meaning |
|---|---|
| Connectome | the complete wiring map of a nervous system |
| Neuron | a brain cell |
| Saccade | a quick sharp turn, as flies make in flight |
| Looming | an object growing bigger in view because it comes closer |
| Spiking model | a computer model where brain cells send short electric "spikes", like real ones |
| Gazebo / ROS 2 | free software for simulating and controlling robots |
| Digital twin | a computer copy of a real machine, used to test it before building it |
| UAV | unmanned aerial vehicle, a drone |
