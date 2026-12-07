export function safeKnowledgeError(message: string): string {
  return /(?:[a-z]:[\\/]|\\\\|\/[^\s/]+)/i.test(message)
    ? "Error details are hidden because they may contain an internal path."
    : message;
}