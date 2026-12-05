// Task renderer registry. A new task type reuses a layout ("pair" | "single") and maps its `renderer`
// (models/judge_tasks.json) to components here: context (above the lenses), side (inside each lens),
// or single (one swipeable card). Adding a task = config entry + (optionally) one small component.
import ReplyContext from "../components/renderers/ReplyContext.svelte";
import ClipOnlyContext from "../components/renderers/ClipOnlyContext.svelte";
import ReplySide from "../components/renderers/ReplySide.svelte";
import ClipSide from "../components/renderers/ClipSide.svelte";
import CommentCard from "../components/renderers/CommentCard.svelte";

export const renderers = {
  reply_pair: { context: ReplyContext, side: ReplySide },
  comment_single: { context: ClipOnlyContext, single: CommentCard },
  clip_pair: { context: null, side: ClipSide },
};
